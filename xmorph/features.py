"""
Unified Brain Tumor Feature Extraction Pipeline
=================================================
Merges 3 scripts into a single pipeline:
  - extract_features.py    (nonlinear dynamics)
  - generate_timeseries.py (boundary time series + shape features)
  - extract_clinical.py    (clinical radiological features)

Outputs per sample:
  1. 36 scalar features (CSV) — for classical ML (SVM, RF, XGBoost)
  2. 256-point time series (NPY) — for deep learning (CNN, LSTM, DTW)

Signal consistency: ALL boundary-based features are computed on the
same spline-resampled 256-point boundary distance series. No mixing
of raw vs smoothed signals.

Feature groups:
  A. Nonlinear dynamics [11]:  Lyapunov, fractal dims, entropies
  B. Boundary shape [16]:      geometry, roughness, spectral, symmetry
  C. Clinical/intensity [9]:  necrosis, ring enhancement, edema, gradients

Total: 36 unique features (after deduplication across scripts)

Usage:
    python -m xmorph.features
    python -m xmorph.features --method curvature_entropy --num_viz 50
    python -m xmorph.features --no_timeseries   # skip .npy output
"""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import cv2
import os
import glob
import json
import random
import argparse
import time as timer
import warnings
from scipy.interpolate import splprep, splev
from scipy import stats
from scipy.spatial.distance import pdist
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.measure import regionprops, find_contours
from skimage import io
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_DATASET = "./data"
DEFAULT_OUTPUT = os.path.expanduser("runs/all_features")

TARGET_POINTS = 256         # boundary resampling length
UPSAMPLING_FACTOR = 4       # mask upsampling for sub-pixel boundary
SMOOTHING_FACTOR = 0        # spline smoothing
ENTROPY_WINDOW = 5          # local entropy window size
MIN_BOUNDARY_POINTS = 10

# Nonlinear feature params
DIM = 2                     # embedding dimension for entropy measures
R_TOL = 0.2                 # tolerance factor (scaled by std)
KMAX = 4                    # max sub-series for Higuchi

SMOOTH = 1e-7               # Dice-style smoothing (numerical stability)
SEED = 42

CLASS_ORDER = ['glioma', 'meningioma', 'pituitary']

AVAILABLE_ENTROPY_METHODS = ['variance', 'pattern_complexity', 'curvature_entropy']

# All 36 features in canonical order
FEATURE_NAMES = [
    # --- Group A: Nonlinear dynamics (11) ---
    'LyExp_1', 'LyExp_2', 'LyExp_3', 'LyExp_4',
    'Higuchi_FD', 'Katz_FD', 'BoxCounting_FD', 'Petrosian_FD',
    'Approximate_Entropy', 'Permutation_Entropy', 'Sample_Entropy',
    # --- Group B: Boundary shape (15) ---
    'extent', 'solidity', 'eccentricity', 'tumor_compactness',
    'std_irregularity', 'skewness', 'kurtosis',
    'mean_roughness', 'spectral_energy_ratio',
    'zero_crossing_rate', 'dominant_frequency',
    'boundary_symmetry', 'max_consecutive_deviation',
    'mean_local_entropy', 'std_local_entropy', 'weight_range',
    # --- Group C: Clinical / intensity (10) ---
    'intensity_q25', 'intensity_median',
    'necrosis_ratio', 'ring_enhancement_index', 'dural_tail_index',
    'enhancement_heterogeneity',
    'edge_sharpness', 'boundary_gradient_asymmetry',
    'peritumoral_edema_index',
]
# Note: 11 + 16 + 9 = 36 (tumor_compactness counted in Group B)


# ============================================================================
# SAFE MATH UTILITIES
# ============================================================================

def safe_std(x):
    s = np.std(x)
    return s if s > 1e-10 else 1.0

def safe_log(x):
    return np.log(np.maximum(x, 1e-15))


# ============================================================================
# BOUNDARY EXTRACTION AND RESAMPLING (from generate_timeseries.py)
# ============================================================================

def upsample_mask(mask, factor):
    if factor <= 1:
        return mask
    h, w = mask.shape
    up = cv2.resize(mask.astype(np.float32), (w * factor, h * factor),
                    interpolation=cv2.INTER_CUBIC)
    return (up > 0.5).astype(bool)


def validate_and_clean_boundary(boundary):
    boundary = np.array(boundary, dtype=np.float64)
    valid = np.all(np.isfinite(boundary), axis=1)
    clean = boundary[valid]
    if len(clean) < 4:
        return boundary

    extent = max(np.ptp(clean[:, 0]), np.ptp(clean[:, 1]))
    min_dist = max(0.01, extent * 0.001)

    unique = [clean[0]]
    for i in range(1, len(clean)):
        if np.linalg.norm(clean[i] - unique[-1]) > min_dist:
            unique.append(clean[i])
    if len(unique) > 1 and np.linalg.norm(unique[-1] - unique[0]) < min_dist:
        unique = unique[:-1]
    unique = np.array(unique)

    if len(unique) < 4:
        min_dist *= 0.1
        unique = [clean[0]]
        for i in range(1, len(clean)):
            if np.linalg.norm(clean[i] - unique[-1]) > min_dist:
                unique.append(clean[i])
        unique = np.array(unique)
        if len(unique) < 4:
            return boundary

    if len(unique) >= 3:
        x, y = unique[:, 0], unique[:, 1]
        area = 0.5 * abs(sum(x[i] * y[(i+1) % len(x)] - x[(i+1) % len(x)] * y[i]
                             for i in range(len(x))))
        perim = np.sum(np.sqrt(np.sum(np.diff(unique, axis=0)**2, axis=1)))
        if perim > 0 and area < (perim**2) * 0.001:
            return boundary

    if len(np.unique(np.round(unique[:, 0], 6))) < 2 or \
       len(np.unique(np.round(unique[:, 1], 6))) < 2:
        return boundary

    return unique


def linear_resample_boundary(boundary, target_points):
    boundary = np.array(boundary, dtype=np.float64)
    clean = [boundary[0]]
    for i in range(1, len(boundary)):
        if not np.allclose(boundary[i], clean[-1], rtol=1e-8):
            clean.append(boundary[i])
    clean = np.array(clean)

    if len(clean) < 2:
        return np.repeat(boundary[0:1], target_points, axis=0)

    diffs = np.diff(clean, axis=0)
    dists = np.sqrt(np.sum(diffs**2, axis=1))
    nonzero = dists > 1e-10
    if not np.any(nonzero):
        return np.repeat(clean[0:1], target_points, axis=0)

    valid_idx = np.concatenate([[True], nonzero])
    clean = clean[valid_idx]
    dists = dists[nonzero]

    cum = np.insert(np.cumsum(dists), 0, 0)
    total = cum[-1]
    if total < 1e-10:
        return np.repeat(clean[0:1], target_points, axis=0)

    targets = np.linspace(0, total * 0.9999, target_points, endpoint=False)
    result = np.zeros((target_points, 2))
    for i, tgt in enumerate(targets):
        idx = np.searchsorted(cum, tgt)
        if idx == 0:
            result[i] = clean[0]
        elif idx >= len(clean):
            result[i] = clean[-1]
        else:
            seg = cum[idx] - cum[idx-1]
            if seg > 1e-10:
                t = np.clip((tgt - cum[idx-1]) / seg, 0, 1)
                result[i] = (1 - t) * clean[idx-1] + t * clean[idx]
            else:
                result[i] = clean[idx-1]
    return result


def smooth_and_resample_boundary(raw_boundary, target_points, smoothing=0):
    boundary = validate_and_clean_boundary(raw_boundary)
    if len(boundary) < 4:
        return linear_resample_boundary(raw_boundary, target_points), False

    if not np.allclose(boundary[0], boundary[-1], rtol=1e-5):
        closed = np.vstack([boundary, boundary[0]])
    else:
        closed = boundary

    x, y = closed[:, 0], closed[:, 1]
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return linear_resample_boundary(raw_boundary, target_points), False

    x_range, y_range = np.ptp(x), np.ptp(y)
    if x_range < 1e-6 or y_range < 1e-6:
        return linear_resample_boundary(raw_boundary, target_points), False

    xm, ym = np.mean(x), np.mean(y)
    scale = max(x_range, y_range)
    xn, yn = (x - xm) / scale, (y - ym) / scale

    n_unique = len(np.unique(np.round(np.column_stack([xn, yn]), 8), axis=0))
    if n_unique < 4:
        return linear_resample_boundary(raw_boundary, target_points), False

    k = min(3, n_unique - 1)
    attempts = [(smoothing, k), (max(0.01, smoothing * 10), k), (0, min(2, n_unique - 1))]
    tck = None
    for s_val, k_val in attempts:
        try:
            tck, _ = splprep([xn, yn], s=s_val, per=True, k=k_val)
            break
        except Exception:
            continue

    if tck is None:
        return linear_resample_boundary(raw_boundary, target_points), False

    u = np.linspace(0, 1, target_points, endpoint=False)
    sx, sy = splev(u, tck)
    sx, sy = sx * scale + xm, sy * scale + ym
    result = np.column_stack([sx, sy])

    if not np.all(np.isfinite(result)):
        return linear_resample_boundary(raw_boundary, target_points), False

    return result, True


# ============================================================================
# LOCAL ENTROPY (from generate_timeseries.py)
# ============================================================================

def local_entropy_variance(distances, window):
    n = len(distances)
    entropy = np.zeros(n)
    half = window // 2
    for i in range(n):
        indices = [(i + j) % n for j in range(-half, half + 1)]
        entropy[i] = np.var(distances[indices])
    return entropy

def local_entropy_pattern_complexity(boundary_points, window):
    n = len(boundary_points)
    entropy = np.zeros(n)
    half = window // 2
    for i in range(n):
        indices = [(i + j) % n for j in range(-half, half + 1)]
        local_pts = boundary_points[indices]
        if len(local_pts) > 2:
            pw = pdist(local_pts)
            if len(pw) > 1:
                mx = np.max(pw)
                normed = pw / mx if mx > 1e-10 else pw
                n_bins = max(3, min(len(pw), 10))
                hist, _ = np.histogram(normed, bins=n_bins, range=(0, 1))
                total = np.sum(hist)
                if total > 0:
                    probs = hist / total
                    probs = probs[probs > 0]
                    entropy[i] = -np.sum(probs * np.log2(probs))
    return entropy

def local_entropy_curvature(boundary_points, window):
    n = len(boundary_points)
    curvatures = np.zeros(n)
    for i in range(n):
        v1 = boundary_points[i] - boundary_points[(i-1) % n]
        v2 = boundary_points[(i+1) % n] - boundary_points[i]
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 1e-10 and n2 > 1e-10:
            curvatures[i] = abs(cross) / (n1 * n2)
    entropy = np.zeros(n)
    half = window // 2
    for i in range(n):
        indices = [(i + j) % n for j in range(-half, half + 1)]
        entropy[i] = np.var(curvatures[indices])
    return entropy

ENTROPY_FUNCTIONS = {
    'variance': lambda bp, d, w: local_entropy_variance(d, w),
    'pattern_complexity': lambda bp, d, w: local_entropy_pattern_complexity(bp, w),
    'curvature_entropy': lambda bp, d, w: local_entropy_curvature(bp, w),
}


# ============================================================================
# GROUP A: NONLINEAR DYNAMICS (from extract_features.py)
# ============================================================================

def lyapunov_exponent(x, dt=1):
    x = x.reshape(-1, 1) if x.ndim == 1 else x
    ndata = x.shape[0]
    if ndata < 20:
        return 0.0, [0.0]*4
    N2, N4, TOL = ndata // 2, ndata // 4, 1e-6
    n_exp = N2 - N4
    if n_exp <= 0:
        return 0.0, [0.0]*4
    exponent = np.zeros(n_exp)
    for idx, i in enumerate(range(N4, N2)):
        dist_best, indx = np.inf, i + 1
        for j in range(ndata - 5):
            if i != j:
                d = np.linalg.norm(x[i] - x[j])
                if d < dist_best:
                    dist_best, indx = d, j
        expn, count = 0.0, 0
        for k in range(1, 6):
            if i + k < ndata and indx + k < ndata:
                d_ik = np.linalg.norm(x[i+k] - x[indx+k])
                d_i0 = np.linalg.norm(x[i] - x[indx])
                if d_ik > TOL and d_i0 > TOL:
                    expn += (np.log(d_ik) - np.log(d_i0)) / k
                    count += 1
        exponent[idx] = expn / max(count, 1)
    lam = float(np.mean(exponent)) / dt
    top4 = list(np.sort(exponent)[::-1][:4])
    while len(top4) < 4:
        top4.append(0.0)
    return lam, top4

def higuchi_fractal_dimension(series, Kmax):
    N = len(series)
    if N < Kmax + 1:
        return np.nan
    L = np.zeros(Kmax)
    for k in range(1, Kmax + 1):
        L_m = np.zeros(k)
        for m in range(1, k + 1):
            limit = (N - m) // k
            if limit <= 0: continue
            idx = np.arange(m - 1, m - 1 + (limit + 1) * k, k)
            idx = idx[idx < N]
            sub = series[idx]
            if len(sub) <= 1: continue
            L_m[m-1] = np.sum(np.abs(np.diff(sub))) * (N - 1) / (limit * k * k)
        L[k-1] = np.mean(L_m)
    xk = 1.0 / np.arange(1, Kmax + 1)
    valid = L > 0
    if np.sum(valid) < 2:
        return np.nan
    return float(np.polyfit(np.log(xk[valid]), np.log(L[valid]), 1)[0])

def katz_fractal_dimension(series):
    N = len(series)
    if N < 3:
        return np.nan
    std = safe_std(series)
    sig = (series - np.mean(series)) / std
    n = N - 1
    L = np.sum(np.sqrt(1 + np.diff(sig)**2))
    if L < 1e-10:
        return np.nan
    indices = np.arange(1, N)
    dist = np.sqrt((1 - (indices + 1))**2 + (sig[0] - sig[indices])**2)
    d = np.max(dist)
    if d < 1e-10:
        return np.nan
    return float(np.log10(n) / (np.log10(n) + np.log10(d / L)))

def box_counting_fractal_dimension(series):
    std = safe_std(series)
    sig = (series - np.mean(series)) / std
    sig = (sig > 0).astype(int)
    width = len(sig)
    if width < 4:
        return np.nan
    p = int(np.ceil(np.log2(width)))
    pw = 2**p
    mz = np.zeros(pw, dtype=bool)
    mz[:width] = sig.astype(bool)
    sb = mz.copy()
    n = np.zeros(p + 1)
    n[p] = np.sum(sb)
    for g in range(p - 1, -1, -1):
        siz = 2**(p - g)
        siz2 = siz // 2
        for i in range(0, pw - siz + 1, siz):
            if i + siz2 < pw:
                sb[i] = sb[i] or sb[i + siz2]
        idx = np.arange(0, pw - siz + 1, siz)
        idx = idx[idx < pw]
        n[g] = np.sum(sb[idx])
    n = n[::-1]
    r = 2.0**np.arange(p + 1)
    if len(n) < 2:
        return np.nan
    df = -np.diff(safe_log(n + 1e-10)) / np.diff(safe_log(r + 1e-10))
    si, ei = min(3, len(df)), min(8, len(df))
    if si >= ei:
        return float(np.mean(df)) if len(df) > 0 else np.nan
    return float(np.mean(df[si:ei]))

def petrosian_fractal_dimension(series, w=None):
    if w is None:
        w = min(len(series) - 1, 50)
    std = safe_std(series)
    sig = (series - np.mean(series)) / std
    N = len(sig)
    if N <= w or w < 3:
        return np.nan
    n_win = min(N - w, 500)
    pfd = np.zeros(n_win)
    for j in range(n_win):
        x1 = sig[j:j + w]
        Bs = np.sign(np.diff(x1))
        Bs[Bs == 0] = 1
        Nd = np.sum(np.abs(np.diff(Bs)) > 0)
        denom = np.log10(w - 1) + np.log10((w - 1) / ((w - 1) + 0.4 * Nd))
        pfd[j] = np.log10(w - 1) / denom if abs(denom) > 1e-10 else np.nan
    return float(np.nanmean(pfd))

def approximate_entropy(series, dim, r):
    N = len(series)
    if N < dim + 2:
        return np.nan
    r_scaled = r * safe_std(series)
    result = np.zeros(2)
    for j in range(2):
        m = dim + j
        if N - m + 1 <= 0:
            return np.nan
        templates = np.array([series[i:i+m] for i in range(N - m + 1)])
        phi = np.zeros(len(templates))
        for i in range(len(templates)):
            dists = np.max(np.abs(templates - templates[i]), axis=1)
            phi[i] = np.sum(dists <= r_scaled) / len(templates)
        result[j] = np.mean(safe_log(phi))
    return float(result[0] - result[1])

def sample_entropy(series, dim, r):
    std = safe_std(series)
    sig = (series - np.mean(series)) / std
    N = len(sig)
    if N < dim + 2:
        return np.nan
    result = np.zeros(2)
    for j in range(2):
        m = dim + j
        if N - m <= 0:
            return np.nan
        templates = np.array([sig[i:i+m] for i in range(N - m + 1)])
        count = np.zeros(N - m)
        for i in range(N - m):
            dists = np.max(np.abs(templates - templates[i]), axis=1)
            matches = np.sum(dists <= r) - 1
            count[i] = matches / (N - m - 1) if (N - m - 1) > 0 else 0
        result[j] = np.mean(count)
    if result[1] < 1e-15 or result[0] < 1e-15:
        return np.nan
    return float(np.log(result[0] / result[1]))

def permutation_entropy(series, L):
    N = len(series)
    if N < L + 1:
        return np.nan
    n_pat = N - L + 1
    patterns = np.array([series[i:i+L] for i in range(n_pat)])
    ordinals = np.array([tuple(np.argsort(p)) for p in patterns])
    unique, counts = np.unique(ordinals, axis=0, return_counts=True)
    probs = counts / n_pat
    return float(-np.sum(probs * np.log(probs)))


# ============================================================================
# GROUP B: BOUNDARY SHAPE FEATURES (from generate_timeseries.py)
# ============================================================================

def compute_information_weights(boundary, distances, method, window, strength=1.0):
    entropy_fn = ENTROPY_FUNCTIONS[method]
    local_entropy = entropy_fn(boundary, distances, window)
    e_min, e_max = np.min(local_entropy), np.max(local_entropy)
    if e_max > e_min:
        normed = (local_entropy - e_min) / (e_max - e_min)
    else:
        normed = np.ones_like(local_entropy)
    weights = 0.1 + normed * strength
    weights = weights / np.mean(weights)
    return weights, local_entropy

def _max_consecutive_run(bool_array):
    max_run = 0
    for target in [True, False]:
        current = 0
        for val in bool_array:
            if val == target:
                current += 1
                max_run = max(max_run, current)
            else:
                current = 0
    return max_run

def extract_boundary_shape_features(boundary, centroid, props, method, window, strength):
    """Extract 15 boundary shape features + weighted time series."""
    distances = np.sqrt(np.sum((boundary - centroid)**2, axis=1))
    mean_radius = np.mean(distances)

    if mean_radius < 1e-6:
        return {fn: np.nan for fn in FEATURE_NAMES[11:27]}, np.ones(TARGET_POINTS), np.ones(TARGET_POINTS)

    standard = distances / mean_radius
    weights, local_entropy = compute_information_weights(
        boundary, distances, method, window, strength
    )
    weighted = standard * weights
    weighted = weighted / np.mean(weighted)

    s = weighted  # shorthand

    # Geometry from regionprops
    bbox = props.bbox
    bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    extent = float(props.area / bbox_area) if bbox_area > 0 else 0.0
    solidity = float(props.area / props.area_convex) if props.area_convex > 0 else 0.0
    eccentricity = float(props.eccentricity)
    perimeter = float(props.perimeter)
    area = float(props.area)
    compactness = float(4 * np.pi * area / (perimeter**2)) if perimeter > 0 else 0.0

    # Statistical
    std_irr = float(np.std(s))
    skewness = float(stats.skew(s))
    kurtosis_val = float(stats.kurtosis(s))

    # Roughness / spectral
    mean_roughness = float(np.mean(np.abs(np.diff(s))))

    fft_vals = np.abs(np.fft.rfft(s - np.mean(s)))
    fft_freqs = np.fft.rfftfreq(len(s))
    fft_power = fft_vals**2
    mid = len(fft_vals) // 2
    low_e = np.sum(fft_vals[:mid]**2)
    high_e = np.sum(fft_vals[mid:]**2)
    spec_ratio = float(low_e / (high_e + 1e-10))

    crossings = np.sum(np.abs(np.diff(np.sign(s - 1.0))) > 0)
    zcr = float(crossings / len(s))

    dom_freq = 0.0
    if len(fft_power) > 1:
        dom_freq = float(fft_freqs[np.argmax(fft_power[1:]) + 1])

    half = len(s) // 2
    if np.std(s[:half]) > 1e-10:
        bnd_sym = float(np.corrcoef(s[:half], s[half:2*half][::-1])[0, 1])
    else:
        bnd_sym = 0.0

    max_consec = _max_consecutive_run(s > 1.0)

    features = {
        'extent': extent,
        'solidity': solidity,
        'eccentricity': eccentricity,
        'tumor_compactness': compactness,
        'std_irregularity': std_irr,
        'skewness': skewness,
        'kurtosis': kurtosis_val,
        'mean_roughness': mean_roughness,
        'spectral_energy_ratio': spec_ratio,
        'zero_crossing_rate': zcr,
        'dominant_frequency': dom_freq,
        'boundary_symmetry': bnd_sym,
        'max_consecutive_deviation': max_consec,
        'mean_local_entropy': float(np.mean(local_entropy)),
        'std_local_entropy': float(np.std(local_entropy)),
        'weight_range': float(np.ptp(weights)),
    }

    return features, weighted, standard


# ============================================================================
# GROUP C: CLINICAL / INTENSITY FEATURES (from extract_clinical.py)
# ============================================================================

def extract_clinical_features(image, mask):
    """Extract 10 clinical features from grayscale image + binary mask."""
    features = {}
    tumor_pixels = image[mask > 0].astype(np.float64)

    # --- Intensity (2) ---
    brain_pixels = image[image > 0].astype(np.float64)
    if len(brain_pixels) > 0 and np.median(brain_pixels) > 1e-10:
        brain_med = np.median(brain_pixels)
        features['intensity_q25'] = float(np.percentile(tumor_pixels, 25) / brain_med)
        features['intensity_median'] = float(np.median(tumor_pixels) / brain_med)
    else:
        features['intensity_q25'] = np.nan
        features['intensity_median'] = np.nan

    # --- Necrosis ratio ---
    if len(tumor_pixels) >= 10:
        med = np.median(tumor_pixels)
        lower = tumor_pixels[tumor_pixels <= med]
        upper = tumor_pixels[tumor_pixels > med]
        features['necrosis_ratio'] = float(np.mean(lower) / np.mean(upper)) \
            if len(upper) > 0 and np.mean(upper) > 1e-10 else np.nan
    else:
        features['necrosis_ratio'] = np.nan

    # --- Ring enhancement index ---
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = cv2.erode(mask, kernel, iterations=2)
    rim_mask = mask - eroded
    rim_px = image[rim_mask > 0].astype(np.float64)
    core_px = image[eroded > 0].astype(np.float64)
    if len(rim_px) >= 5 and len(core_px) >= 5 and np.mean(core_px) > 1e-10:
        features['ring_enhancement_index'] = float(np.mean(rim_px) / np.mean(core_px))
    else:
        features['ring_enhancement_index'] = np.nan

    # --- Dural tail index (local threshold) ---
    if len(rim_px) >= 5:
        local_thresh = np.mean(rim_px)
        kernel_lg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        dilated = cv2.dilate(mask, kernel_lg, iterations=2)
        surround = dilated - mask
        surr_px = image[surround > 0].astype(np.float64)
        tumor_area = np.sum(mask > 0)
        if len(surr_px) > 0 and tumor_area > 0:
            features['dural_tail_index'] = float(np.sum(surr_px > local_thresh) / tumor_area)
        else:
            features['dural_tail_index'] = np.nan
    else:
        features['dural_tail_index'] = np.nan

    # --- Enhancement heterogeneity (CV) ---
    if len(tumor_pixels) >= 10 and np.mean(tumor_pixels) > 1e-10:
        features['enhancement_heterogeneity'] = float(np.std(tumor_pixels) / np.mean(tumor_pixels))
    else:
        features['enhancement_heterogeneity'] = np.nan

    # --- Edge sharpness ---
    grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        bnd_mask = np.zeros_like(mask)
        cv2.drawContours(bnd_mask, contours, -1, 255, 3)
        bnd_grads = grad_mag[bnd_mask > 0]
        brain_mean = np.mean(brain_pixels) if len(brain_pixels) > 0 else 1.0
        if len(bnd_grads) >= 5 and brain_mean > 1e-10:
            features['edge_sharpness'] = float(np.mean(bnd_grads) / brain_mean)
        else:
            features['edge_sharpness'] = np.nan

        # --- Boundary gradient asymmetry ---
        contour = max(contours, key=cv2.contourArea)
        gvals = []
        for pt in contour:
            y, x = pt[0][1], pt[0][0]
            if 0 <= y < image.shape[0] and 0 <= x < image.shape[1]:
                gvals.append(grad_mag[y, x])
        if len(gvals) >= 10:
            gvals = np.array(gvals, dtype=np.float64)
            gm = np.mean(gvals)
            features['boundary_gradient_asymmetry'] = float(np.std(gvals) / gm) if gm > 1e-10 else np.nan
        else:
            features['boundary_gradient_asymmetry'] = np.nan
    else:
        features['edge_sharpness'] = np.nan
        features['boundary_gradient_asymmetry'] = np.nan

    # --- Peritumoral edema index ---
    if len(tumor_pixels) >= 10:
        tumor_mean = np.mean(tumor_pixels)
        edema_thresh = tumor_mean * 0.7
        kernel_lg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        dilated = cv2.dilate(mask, kernel_lg, iterations=2)
        surround = dilated - mask
        surr_brain = (surround > 0) & (image > 10)
        surr_px = image[surr_brain].astype(np.float64)
        if len(surr_px) >= 10:
            features['peritumoral_edema_index'] = float(np.sum(surr_px < edema_thresh) / len(surr_px))
        else:
            features['peritumoral_edema_index'] = np.nan
    else:
        features['peritumoral_edema_index'] = np.nan

    return features


# ============================================================================
# UNIFIED SAMPLE PROCESSING
# ============================================================================

def process_sample(image_path, mask_path, method, window, strength):
    """
    Extract ALL 36 features + 256-point time series from one sample.
    Single load of image+mask, single pass.
    """
    # --- Load ---
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask_raw is None:
        return None, None, None, 'read_failed'

    if image.shape != mask_raw.shape:
        raise ValueError("Mask and image dimensions differ")
    mask = ((mask_raw > (0 if mask_raw.max() <= 1 else 127))*255).astype(np.uint8)

    if np.sum(mask > 0) < 10:
        return None, None, None, 'empty_mask'

    # --- Regionprops (shared) ---
    mask_bool = (mask > 0).astype(bool)
    props_list = regionprops(mask_bool.astype(int))
    if not props_list:
        return None, None, None, 'no_regions'
    props = props_list[0]
    centroid = np.array(props.centroid)

    # --- Extract spline-resampled boundary (shared signal for all boundary features) ---
    up_mask = upsample_mask(mask_bool, UPSAMPLING_FACTOR)
    contours_sk = find_contours(up_mask.astype(float), 0.5)
    if not contours_sk:
        return None, None, None, 'no_contours'

    raw_boundary = max(contours_sk, key=len) / UPSAMPLING_FACTOR
    if len(raw_boundary) < MIN_BOUNDARY_POINTS:
        return None, None, None, 'too_few_points'

    boundary, spline_ok = smooth_and_resample_boundary(
        raw_boundary, TARGET_POINTS, SMOOTHING_FACTOR
    )

    # Distance series (the shared 1D signal)
    distances = np.sqrt(np.sum((boundary - centroid)**2, axis=1))

    # === GROUP A: Nonlinear dynamics ===
    features_a = {}
    try:
        _, top4 = lyapunov_exponent(distances)
        features_a['LyExp_1'] = top4[0]
        features_a['LyExp_2'] = top4[1]
        features_a['LyExp_3'] = top4[2]
        features_a['LyExp_4'] = top4[3]
        features_a['Higuchi_FD'] = higuchi_fractal_dimension(distances, KMAX)
        features_a['Katz_FD'] = katz_fractal_dimension(distances)
        features_a['BoxCounting_FD'] = box_counting_fractal_dimension(distances)
        features_a['Petrosian_FD'] = petrosian_fractal_dimension(distances)
        features_a['Approximate_Entropy'] = approximate_entropy(distances, DIM, R_TOL)
        features_a['Permutation_Entropy'] = permutation_entropy(distances, DIM + 1)
        features_a['Sample_Entropy'] = sample_entropy(distances, DIM, R_TOL)
    except Exception:
        for fn in FEATURE_NAMES[:11]:
            features_a.setdefault(fn, np.nan)

    # === GROUP B: Boundary shape ===
    features_b, weighted_ts, standard_ts = extract_boundary_shape_features(
        boundary, centroid, props, method, window, strength
    )

    # === GROUP C: Clinical / intensity ===
    features_c = extract_clinical_features(image, mask)

    # --- Merge all ---
    all_features = {}
    all_features.update(features_a)
    all_features.update(features_b)
    all_features.update(features_c)

    return all_features, weighted_ts, standard_ts, 'ok'


# ============================================================================
# SAMPLE COLLECTION
# ============================================================================

def collect_samples(dataset_folder):
    samples = []
    for class_idx, class_name in enumerate(CLASS_ORDER):
        class_folder = os.path.join(dataset_folder, class_name)
        if not os.path.exists(class_folder):
            print(f"  WARNING: {class_folder} not found")
            continue
        image_files = sorted(glob.glob(os.path.join(class_folder, "*_image.png")))
        count = 0
        for img_path in image_files:
            base = os.path.basename(img_path).replace('_image.png', '')
            mask_path = os.path.join(class_folder, f"{base}_mask.png")
            if os.path.exists(mask_path):
                samples.append({
                    'image_path': img_path, 'mask_path': mask_path,
                    'class_name': class_name, 'class_idx': class_idx,
                    'sample_id': base,
                })
                count += 1
        print(f"  {class_name}: {count} samples")
    print(f"  Total: {len(samples)}")
    return samples


# ============================================================================
# VISUALIZATION
# ============================================================================

def save_sample_visualization(sample, features, save_path):
    """4-row summary visualization for one sample."""
    image = cv2.imread(str(sample['image_path']), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(sample['mask_path']), cv2.IMREAD_GRAYSCALE)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tumor_pixels = image[mask > 0]

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(f"{sample['class_name'].upper()} - {sample['sample_id']}  |  "
                 f"36 Features Extracted",
                 fontsize=14, fontweight='bold')

    # 1. Original + mask overlay
    rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    overlay = rgb.copy()
    overlay[mask > 0] = [255, 0, 0]
    axes[0, 0].imshow(cv2.addWeighted(rgb, 0.6, overlay, 0.4, 0))
    axes[0, 0].set_title('Image + Tumor Mask', fontweight='bold')
    axes[0, 0].axis('off')

    # 2. Edge sharpness
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    gm = np.sqrt(gx**2 + gy**2)
    gm_disp = gm / (gm.max() + 1e-10)
    rgb2 = (plt.cm.hot(gm_disp)[:, :, :3] * 255).astype(np.uint8)
    bnd_mask = np.zeros_like(mask)
    if contours:
        cv2.drawContours(bnd_mask, contours, -1, 255, 3)
    rgb2[bnd_mask > 0] = [0, 255, 0]
    es = features.get('edge_sharpness', np.nan)
    ga = features.get('boundary_gradient_asymmetry', np.nan)
    axes[0, 1].imshow(rgb2)
    axes[0, 1].set_title(f'Edge Sharpness: {es:.3f}\n'
                          f'Gradient Asym: {ga:.3f}', fontweight='bold')
    axes[0, 1].axis('off')

    # 3. Clinical features bar chart
    clin_names = ['necrosis\nratio', 'ring\nenhance', 'dural\ntail',
                  'hetero\ngeneity', 'edge\nsharp', 'grad\nasym', 'edema\nindex']
    clin_keys = ['necrosis_ratio', 'ring_enhancement_index', 'dural_tail_index',
                 'enhancement_heterogeneity', 'edge_sharpness',
                 'boundary_gradient_asymmetry', 'peritumoral_edema_index']
    clin_vals = [features.get(k, 0) for k in clin_keys]
    clin_vals = [v if not np.isnan(v) else 0 for v in clin_vals]
    colors_c = ['#F44336', '#FF9800', '#FFC107', '#4CAF50', '#2196F3', '#673AB7', '#00BCD4']
    bars = axes[0, 2].bar(clin_names, clin_vals, color=colors_c, edgecolor='black', alpha=0.85)
    for bar, val in zip(bars, clin_vals):
        axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=7)
    axes[0, 2].set_title('Clinical Features', fontweight='bold')
    axes[0, 2].grid(True, alpha=0.3, axis='y')

    # 4. Fractal dims bar chart
    fd_names = ['Higuchi', 'Katz', 'BoxCount', 'Petrosian']
    fd_keys = ['Higuchi_FD', 'Katz_FD', 'BoxCounting_FD', 'Petrosian_FD']
    fd_vals = [features.get(k, 0) for k in fd_keys]
    fd_vals = [v if not np.isnan(v) else 0 for v in fd_vals]
    axes[1, 0].bar(fd_names, fd_vals, color=['#2196F3', '#4CAF50', '#FF9800', '#9C27B0'],
                    edgecolor='black', alpha=0.85)
    for bar, val in zip(axes[1, 0].patches, fd_vals):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    axes[1, 0].set_title('Fractal Dimensions', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # 5. Entropies + Lyapunov bar chart
    ent_names = ['Lyapunov', 'ApEn', 'PermEn', 'SampEn']
    ent_keys = ['LyExp_1', 'Approximate_Entropy', 'Permutation_Entropy', 'Sample_Entropy']
    ent_vals = [features.get(k, 0) for k in ent_keys]
    ent_vals = [v if not np.isnan(v) else 0 for v in ent_vals]
    axes[1, 1].bar(ent_names, ent_vals, color=['#F44336', '#E91E63', '#673AB7', '#00BCD4'],
                    edgecolor='black', alpha=0.85)
    for bar, val in zip(axes[1, 1].patches, ent_vals):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    axes[1, 1].set_title('Lyapunov + Entropies', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    # 6. Feature summary text
    axes[1, 2].axis('off')
    lines = [f"{'Feature':>30s}   Value", "-" * 42]
    for fn in FEATURE_NAMES:
        val = features.get(fn, np.nan)
        vs = f'{val:.4f}' if not np.isnan(val) else 'NaN'
        lines.append(f'{fn:>30s}   {vs}')
    axes[1, 2].text(0.02, 0.98, '\n'.join(lines), transform=axes[1, 2].transAxes,
                    fontsize=7, va='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    axes[1, 2].set_title('All 36 Features', fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_class_summary_plots(df, output_dir):
    """Box plots of all features by tumor class."""
    ok_df = df[df['status'] == 'ok'].copy()
    if len(ok_df) == 0:
        return

    n = len(FEATURE_NAMES)
    n_cols = 6
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows))
    axes = axes.flatten()

    colors = {'glioma': '#F44336', 'meningioma': '#2196F3', 'pituitary': '#4CAF50'}

    for i, fn in enumerate(FEATURE_NAMES):
        ax = axes[i]
        data, labels, box_colors = [], [], []
        for cn in CLASS_ORDER:
            vals = ok_df.loc[ok_df['class_name'] == cn, fn].dropna()
            if len(vals) > 0:
                data.append(vals.values)
                labels.append(cn[:4].title())
                box_colors.append(colors.get(cn, 'gray'))
        if data:
            bp = ax.boxplot(data, labels=labels, patch_artist=True)
            for patch, c in zip(bp['boxes'], box_colors):
                patch.set_facecolor(c)
                patch.set_alpha(0.6)
        ax.set_title(fn, fontsize=7, fontweight='bold')
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.3, axis='y')

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('All 36 Features — Distribution by Tumor Class',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(output_dir, 'feature_distributions_all.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Class distributions: {path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Unified brain tumor feature extraction pipeline."
    )
    parser.add_argument('--dataset', default=DEFAULT_DATASET)
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    parser.add_argument('--method', default='variance',
                        choices=AVAILABLE_ENTROPY_METHODS,
                        help='Local entropy method for info-weighting')
    parser.add_argument('--strength', type=float, default=1.0,
                        help='Information weighting strength')
    parser.add_argument('--window', type=int, default=ENTROPY_WINDOW)
    parser.add_argument('--num_viz', type=int, default=20)
    parser.add_argument('--no_timeseries', action='store_true',
                        help='Skip saving .npy time series files')
    args = parser.parse_args()

    print("=" * 70)
    print("Unified Brain Tumor Feature Extraction Pipeline")
    print("=" * 70)
    print(f"  Dataset:     {args.dataset}")
    print(f"  Output:      {args.output}")
    print(f"  Features:    {len(FEATURE_NAMES)} scalar + 256-pt time series")
    print(f"  Entropy:     {args.method} (strength={args.strength}, window={args.window})")
    print(f"  Viz:         {args.num_viz} samples")
    print()

    os.makedirs(args.output, exist_ok=True)
    viz_dir = os.path.join(args.output, 'visualizations')
    if args.num_viz > 0:
        os.makedirs(viz_dir, exist_ok=True)

    # Collect
    print("Collecting samples (non_tumor excluded — no masks)...")
    samples = collect_samples(args.dataset)
    if not samples:
        print("ERROR: No samples found!")
        return

    # Viz selection
    random.seed(SEED)
    viz_indices = set()
    if args.num_viz > 0:
        viz_indices = set(random.sample(range(len(samples)),
                                        min(args.num_viz, len(samples))))

    # Extract
    print(f"\nExtracting {len(FEATURE_NAMES)} features per sample...")
    t0 = timer.time()

    results = []
    all_weighted_ts = []
    all_standard_ts = []
    all_labels = []
    statuses = {'ok': 0, 'failed': 0}

    for i, sample in enumerate(tqdm(samples, desc="  Processing")):
        feats, w_ts, s_ts, status = process_sample(
            sample['image_path'], sample['mask_path'],
            args.method, args.window, args.strength
        )

        row = {
            'sample_id': sample['sample_id'],
            'class_name': sample['class_name'],
            'label': sample['class_idx'],
            'status': status,
        }

        if feats is not None:
            row.update(feats)
            all_weighted_ts.append(w_ts)
            all_standard_ts.append(s_ts)
            all_labels.append(sample['class_idx'])
            statuses['ok'] += 1

            if i in viz_indices:
                try:
                    save_sample_visualization(
                        sample, feats,
                        os.path.join(viz_dir, f"{sample['class_name']}_{sample['sample_id']}.png")
                    )
                except Exception:
                    pass
        else:
            for fn in FEATURE_NAMES:
                row[fn] = np.nan
            statuses['failed'] += 1

        results.append(row)

    elapsed = timer.time() - t0
    print(f"\nExtraction completed in {elapsed / 60:.1f} min "
          f"({elapsed / len(samples):.2f} sec/sample)")

    # Build DataFrame
    df = pd.DataFrame(results)
    id_cols = ['sample_id', 'class_name', 'label', 'status']
    col_order = id_cols + FEATURE_NAMES
    df = df[[c for c in col_order if c in df.columns]]

    # Save CSV
    csv_path = os.path.join(args.output, 'all_features.csv')
    df.to_csv(csv_path, index=False)

    # Save time series
    if not args.no_timeseries and all_weighted_ts:
        np.save(os.path.join(args.output, 'weighted_timeseries.npy'),
                np.array(all_weighted_ts))
        np.save(os.path.join(args.output, 'standard_timeseries.npy'),
                np.array(all_standard_ts))
        np.save(os.path.join(args.output, 'labels.npy'),
                np.array(all_labels))

    # Report
    ok_df = df[df['status'] == 'ok']
    print(f"\n{'='*70}")
    print("EXTRACTION SUMMARY")
    print(f"{'='*70}")
    print(f"  Total:      {len(df)}")
    print(f"  Successful: {statuses['ok']}")
    print(f"  Failed:     {statuses['failed']}")

    print(f"\n  Per-class:")
    for cn in CLASS_ORDER:
        n = len(ok_df[ok_df['class_name'] == cn])
        print(f"    {cn}: {n}")

    # NaN report
    nan_counts = ok_df[FEATURE_NAMES].isna().sum()
    nan_features = [(fn, int(nan_counts[fn])) for fn in FEATURE_NAMES if nan_counts[fn] > 0]
    if nan_features:
        print(f"\n  Features with NaN:")
        for fn, nc in nan_features:
            print(f"    {fn}: {nc} ({100*nc/len(ok_df):.1f}%)")

    # Feature stats
    if len(ok_df) > 0:
        print(f"\n  Feature statistics (n={len(ok_df)}):")
        desc = ok_df[FEATURE_NAMES].describe().loc[['mean', 'std']]
        for fn in FEATURE_NAMES:
            print(f"    {fn:>30s}: mean={desc.loc['mean', fn]:>8.4f}  "
                  f"std={desc.loc['std', fn]:>8.4f}")

    # Plots
    if len(ok_df) > 0:
        save_class_summary_plots(df, args.output)

    # Save summary JSON
    summary = {
        'total_samples': len(df),
        'successful': statuses['ok'],
        'failed': statuses['failed'],
        'n_features': len(FEATURE_NAMES),
        'features': FEATURE_NAMES,
        'entropy_method': args.method,
        'entropy_strength': args.strength,
        'entropy_window': args.window,
        'target_points': TARGET_POINTS,
        'elapsed_seconds': round(elapsed, 1),
        'per_class': {},
    }
    for cn in CLASS_ORDER:
        cn_mask = ok_df['class_name'] == cn
        cs = {'count': int(cn_mask.sum())}
        if cn_mask.sum() > 0:
            for fn in FEATURE_NAMES:
                vals = ok_df.loc[cn_mask, fn].dropna()
                if len(vals) > 0:
                    cs[fn] = {'mean': round(float(vals.mean()), 6),
                              'std': round(float(vals.std()), 6)}
        summary['per_class'][cn] = cs

    json_path = os.path.join(args.output, 'extraction_summary.json')
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Outputs:")
    print(f"    {csv_path}")
    print(f"    {json_path}")
    if not args.no_timeseries and all_weighted_ts:
        print(f"    {args.output}/weighted_timeseries.npy  ({len(all_weighted_ts)} x {TARGET_POINTS})")
        print(f"    {args.output}/standard_timeseries.npy")
        print(f"    {args.output}/labels.npy")
    if args.num_viz > 0:
        print(f"    {viz_dir}/  ({len(viz_indices)} samples)")
    print(f"    {args.output}/feature_distributions_all.png")

    print(f"\n{'='*70}")
    print("DONE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
