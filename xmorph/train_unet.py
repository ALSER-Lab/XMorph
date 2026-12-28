"""
U-Net Brain Tumor Segmentation — Train + Evaluate
===================================================
Clean rewrite of the notebook U-Net script.
Uses the SAME split, augmentation, loss design, and eval logic as
DeepLabV3 v2 so results are directly comparable.

Architecture: Standard U-Net (encoder-decoder with skip connections)
  - 4 downsampling blocks: 64→128→256→512→1024
  - 4 upsampling blocks with skip connections
  - ConvTranspose2d upsampling (bilinear=False)
  - ~31M parameters

Fixes from original notebook script:
  - Dice smoothing: 1 → 1e-7
  - Added non-tumor class support
  - True-negative handling for non-tumor samples
  - Proper stratified train/val/test split (60/20/20)
  - Evaluates on test set only (no data leakage)
  - Mixed precision (AMP)
  - Batched evaluation with DataLoader
  - Class-weighted loss (upweights glioma)
  - Stronger augmentation (elastic deform, noise, blur)
  - 512×512 input (was 256)
  - Gradient clipping
  - Periodic checkpoints
  - Headless matplotlib
  - Removed all Colab/Drive code
"""

import matplotlib
matplotlib.use('Agg')  # headless — must be before pyplot import

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import torchvision.transforms as transforms
import torch.nn.functional as F

import numpy as np
import cv2
import os
import glob
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import jaccard_score, precision_score, recall_score, f1_score
import pandas as pd
from tqdm import tqdm
import json
import random
import time
from scipy.ndimage import gaussian_filter, map_coordinates

# ============================================================================
# CONFIGURATION
# ============================================================================

DATASET_FOLDER = os.environ.get("XMORPH_DATA","data")
OUTPUT_FOLDER = os.path.expanduser("runs/unet")

BATCH_SIZE = 8
NUM_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
NUM_WORKERS = 4
CHECKPOINT_EVERY = 10
IMAGE_SIZE = 512
SEED = 42                # same seed as DeepLabV3 v2 → same split
SMOOTH = 1e-7

# Class weights — same as DeepLabV3 v2 for fair comparison
CLASS_WEIGHTS = {
    'glioma': 2.0,
    'meningioma': 0.8,
    'pituitary': 1.2,
    'non_tumor': 0.5,
}

# ============================================================================
# U-NET ARCHITECTURE
# ============================================================================

class DoubleConv(nn.Module):
    """(Conv2d → BN → ReLU) × 2"""
    def __init__(self, in_ch, out_ch, mid_ch=None):
        super().__init__()
        mid_ch = mid_ch or out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """MaxPool → DoubleConv"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.pool_conv(x)


class Up(nn.Module):
    """Upsample → concat skip → DoubleConv"""
    def __init__(self, in_ch, out_ch, bilinear=False):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch, in_ch // 2)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # Pad if sizes don't match exactly
        dy = x2.size(2) - x1.size(2)
        dx = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class UNet(nn.Module):
    """Standard U-Net: 4 down + 4 up with skip connections."""
    def __init__(self, n_channels=3, n_classes=2, bilinear=False):
        super().__init__()
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


# ============================================================================
# AUGMENTATION (same as DeepLabV3 v2)
# ============================================================================

def elastic_deformation(image, mask, alpha=80, sigma=10):
    shape = image.shape[:2]
    dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma) * alpha
    y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')
    iy = np.clip(y + dy, 0, shape[0] - 1).astype(np.float64)
    ix = np.clip(x + dx, 0, shape[1] - 1).astype(np.float64)
    warped_img = np.zeros_like(image)
    for c in range(image.shape[2]):
        warped_img[:, :, c] = map_coordinates(image[:, :, c], [iy, ix], order=1, mode='reflect')
    warped_mask = map_coordinates(mask, [iy, ix], order=0, mode='reflect').astype(np.uint8)
    return warped_img, warped_mask


def augment_sample(image, mask):
    if np.random.random() > 0.5:
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
    if np.random.random() > 0.7:
        image = cv2.flip(image, 0)
        mask = cv2.flip(mask, 0)
    if np.random.random() > 0.6:
        angle = np.random.uniform(-20, 20)
        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        image = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_REFLECT)
    if np.random.random() > 0.7:
        image, mask = elastic_deformation(image, mask)
    if np.random.random() > 0.5:
        alpha = np.random.uniform(0.7, 1.3)
        beta = np.random.uniform(-25, 25)
        image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    if np.random.random() > 0.7:
        noise = np.random.normal(0, 8, image.shape).astype(np.float32)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if np.random.random() > 0.8:
        ksize = np.random.choice([3, 5])
        image = cv2.GaussianBlur(image, (ksize, ksize), 0)
    return image, mask


# ============================================================================
# DATASET (same as DeepLabV3 v2)
# ============================================================================

class BrainTumorDataset(Dataset):
    def __init__(self, dataset_folder, sample_ids=None, transform=None, augment=False):
        self.dataset_folder = dataset_folder
        self.transform = transform
        self.augment = augment
        self.samples = []

        for class_name in ['glioma', 'meningioma', 'pituitary', 'non_tumor']:
            class_folder = os.path.join(dataset_folder, class_name)
            if not os.path.exists(class_folder):
                print(f"WARNING: {class_folder} not found")
                continue

            if class_name == 'non_tumor':
                seen = set()
                for ext in ['*.jpg', '*.jpeg', '*.png']:
                    for fpath in glob.glob(os.path.join(class_folder, ext)):
                        fname = os.path.basename(fpath)
                        if '_mask' in fname:
                            continue
                        base = fname
                        for suffix in ['_image.png', '_image.jpg', '_image.jpeg',
                                       '.png', '.jpg', '.jpeg']:
                            if base.endswith(suffix):
                                base = base[:-len(suffix)]
                                break
                        if base in seen:
                            continue
                        seen.add(base)
                        if sample_ids is None or (class_name, base) in sample_ids:
                            self.samples.append({
                                'image_path': fpath, 'mask_path': None,
                                'class_name': class_name, 'sample_id': base,
                            })
                loaded = len([s for s in self.samples if s['class_name'] == class_name])
                print(f"  {class_name}: {len(seen)} unique, {loaded} loaded")
            else:
                image_files = glob.glob(os.path.join(class_folder, "*_image.png"))
                loaded = 0
                for img_path in image_files:
                    base = os.path.basename(img_path).replace('_image.png', '')
                    mask_path = os.path.join(class_folder, f"{base}_mask.png")
                    if os.path.exists(mask_path):
                        if sample_ids is None or (class_name, base) in sample_ids:
                            self.samples.append({
                                'image_path': img_path, 'mask_path': mask_path,
                                'class_name': class_name, 'sample_id': base,
                            })
                            loaded += 1
                print(f"  {class_name}: {len(image_files)} images, {loaded} loaded")

        if sample_ids is not None and (len(self.samples)!=len(sample_ids) or {(x["class_name"],x["sample_id"]) for x in self.samples}!=set(sample_ids)):
            raise ValueError("Loaded samples do not match partition")
        print(f"  Total: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = cv2.imread(sample['image_path'])
        if image is None:
            raise RuntimeError(f"Failed to read: {sample['image_path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if sample['mask_path'] is not None:
            mask = cv2.imread(sample['mask_path'], cv2.IMREAD_GRAYSCALE)
            mask = (mask > 0).astype(np.uint8)
        else:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)

        if self.augment:
            image, mask = augment_sample(image, mask)

        if self.transform:
            image = Image.fromarray(image)
            image = self.transform(image)
            mask = cv2.resize(mask, (IMAGE_SIZE, IMAGE_SIZE),
                              interpolation=cv2.INTER_NEAREST)
            mask = torch.from_numpy(mask).long()

        return {
            'image': image, 'mask': mask,
            'class_name': sample['class_name'], 'sample_id': sample['sample_id'],
        }


# ============================================================================
# DATA SPLIT (same seed as DeepLabV3 v2)
# ============================================================================

from xmorph.splits import create_split, flatten_ids



# ============================================================================
# METRICS (with true-negative handling)
# ============================================================================

def compute_sample_metrics(pred_mask, true_mask):
    pred_flat = pred_mask.flatten().astype(bool)
    true_flat = true_mask.flatten().astype(bool)

    if pred_flat.sum() == 0 and true_flat.sum() == 0:
        return {
            'dice_score': 1.0, 'iou_score': 1.0,
            'precision': 1.0, 'recall': 1.0, 'f1_score': 1.0,
        }

    intersection = (pred_flat & true_flat).sum()
    union = pred_flat.sum() + true_flat.sum()
    dice = (2.0 * intersection + SMOOTH) / (union + SMOOTH)

    return {
        'dice_score': float(dice),
        'iou_score': float(jaccard_score(true_flat, pred_flat,
                                         average='binary', zero_division=0)),
        'precision': float(precision_score(true_flat, pred_flat,
                                           average='binary', zero_division=0)),
        'recall': float(recall_score(true_flat, pred_flat,
                                     average='binary', zero_division=0)),
        'f1_score': float(f1_score(true_flat, pred_flat,
                                   average='binary', zero_division=0)),
    }


# ============================================================================
# CLASS-WEIGHTED LOSS (same as DeepLabV3 v2)
# ============================================================================

class ClassWeightedSegLoss(nn.Module):
    def __init__(self, class_weights, label_smoothing=0.1):
        super().__init__()
        self.class_weights = class_weights
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing,
                                           reduction='none')

    def forward(self, pred_logits, target, class_names):
        B = pred_logits.shape[0]
        weights = torch.tensor(
            [self.class_weights.get(cn, 1.0) for cn in class_names],
            device=pred_logits.device, dtype=pred_logits.dtype
        )

        ce_per_pixel = self.ce_loss(pred_logits, target)
        ce_per_sample = ce_per_pixel.mean(dim=(1, 2))
        weighted_ce = (ce_per_sample * weights).mean()

        pred_prob = torch.softmax(pred_logits, dim=1)[:, 1]
        target_f = target.float()
        intersection = (pred_prob * target_f).sum(dim=(1, 2))
        union = pred_prob.sum(dim=(1, 2)) + target_f.sum(dim=(1, 2))
        dice_per_sample = 1.0 - (2.0 * intersection + SMOOTH) / (union + SMOOTH)
        weighted_dice = (dice_per_sample * weights).mean()

        return weighted_ce + weighted_dice


# ============================================================================
# TRAINER
# ============================================================================

class Trainer:
    def __init__(self, device):
        self.device = device
        self.model = UNet(n_channels=3, n_classes=2, bilinear=False).to(device)

        param_count = sum(p.numel() for p in self.model.parameters())
        print(f"  U-Net parameters: {param_count:,}")

        self.criterion = ClassWeightedSegLoss(
            class_weights=CLASS_WEIGHTS, label_smoothing=0.1
        )
        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
        )
        self.scaler = GradScaler()

        self.best_dice = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_metrics_history = []

    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0.0
        for batch in tqdm(loader, desc="  Train", leave=False):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            class_names = batch['class_name']

            self.optimizer.zero_grad()
            with autocast():
                outputs = self.model(images)
                loss = self.criterion(outputs, masks, class_names)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
        return total_loss / len(loader)

    @torch.no_grad()
    def validate_epoch(self, loader):
        self.model.eval()
        total_loss = 0.0
        all_preds, all_targets = [], []

        for batch in tqdm(loader, desc="  Val  ", leave=False):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            class_names = batch['class_name']

            with autocast():
                outputs = self.model(images)
                loss = self.criterion(outputs, masks, class_names)

            total_loss += loss.item()
            all_preds.append(torch.argmax(outputs, dim=1).cpu().numpy())
            all_targets.append(masks.cpu().numpy())

        all_preds = np.concatenate(all_preds).flatten().astype(bool)
        all_targets = np.concatenate(all_targets).flatten().astype(bool)

        intersection = (all_preds & all_targets).sum()
        union = all_preds.sum() + all_targets.sum()
        dice = (2.0 * intersection + SMOOTH) / (union + SMOOTH)

        metrics = {
            'dice_score': float(dice),
            'iou_score': float(jaccard_score(all_targets, all_preds,
                                             average='binary', zero_division=0)),
            'f1_score': float(f1_score(all_targets, all_preds,
                                       average='binary', zero_division=0)),
        }
        return total_loss / len(loader), metrics

    def train(self, train_loader, val_loader, save_dir):
        epochs_no_improve = 0
        t0 = time.time()

        for epoch in range(1, NUM_EPOCHS + 1):
            print(f"\nEpoch {epoch}/{NUM_EPOCHS}  "
                  f"(lr={self.optimizer.param_groups[0]['lr']:.2e})")

            train_loss = self.train_epoch(train_loader)
            val_loss, val_metrics = self.validate_epoch(val_loader)
            self.scheduler.step()

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_metrics_history.append(val_metrics)

            print(f"  Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val Dice: {val_metrics['dice_score']:.4f} | "
                  f"Val IoU: {val_metrics['iou_score']:.4f}")

            if val_metrics['dice_score'] > self.best_dice:
                self.best_dice = val_metrics['dice_score']
                epochs_no_improve = 0
                self._save_checkpoint(save_dir, 'best_model.pth', epoch, val_metrics)
                print(f"  >>> Best model saved (Dice: {self.best_dice:.4f})")
            else:
                epochs_no_improve += 1

            if epoch % CHECKPOINT_EVERY == 0:
                self._save_checkpoint(save_dir, f'checkpoint_epoch{epoch}.pth',
                                      epoch, val_metrics)
                print(f"  Periodic checkpoint saved (epoch {epoch})")

            if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
                print(f"\n  Early stopping at epoch {epoch} "
                      f"(no improvement for {EARLY_STOPPING_PATIENCE} epochs)")
                break

        elapsed = time.time() - t0
        print(f"\nTraining complete in {elapsed / 60:.1f} min. "
              f"Best Dice: {self.best_dice:.4f}")

    def _save_checkpoint(self, save_dir, filename, epoch, val_metrics):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'best_dice': self.best_dice,
            'epoch': epoch,
            'val_metrics': val_metrics,
            'config': {
                'model': 'UNet',
                'batch_size': BATCH_SIZE,
                'lr': LEARNING_RATE,
                'image_size': IMAGE_SIZE,
                'smooth': SMOOTH,
                'class_weights': CLASS_WEIGHTS,
            }
        }, os.path.join(save_dir, filename))


# ============================================================================
# TEST EVALUATION (batched)
# ============================================================================

def evaluate_test_set(model_path, dataset_folder, test_split, output_folder, device):
    print("\n" + "=" * 70)
    print("EVALUATING U-NET ON TEST SET")
    print("=" * 70)

    model = UNet(n_channels=3, n_classes=2, bilinear=False).to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"  Loaded checkpoint: epoch {checkpoint.get('epoch', '?')}, "
          f"best Dice {checkpoint.get('best_dice', '?')}")

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    test_ids = flatten_ids({'test': test_split}, 'test')
    test_dataset = BrainTumorDataset(
        dataset_folder, sample_ids=test_ids, transform=transform, augment=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    results = []
    metrics_by_class = {c: [] for c in ['glioma', 'meningioma', 'pituitary', 'non_tumor']}

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="  Test"):
            images = batch['image'].to(device)
            masks = batch['mask'].numpy()
            class_names = batch['class_name']
            sample_ids = batch['sample_id']

            with autocast():
                outputs = model(images)

            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            for j in range(len(images)):
                metrics = compute_sample_metrics(preds[j], masks[j])
                results.append({
                    'sample_id': sample_ids[j],
                    'class_name': class_names[j],
                    **metrics,
                })
                metrics_by_class[class_names[j]].append(metrics)

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(output_folder, 'test_results.csv'), index=False)

    # Summary
    summary = {'by_class': {}, 'overall': {}}
    all_flat = []
    class_order = ['glioma', 'meningioma', 'pituitary', 'non_tumor']

    for cn in class_order:
        cm = metrics_by_class[cn]
        if not cm:
            continue
        summary['by_class'][cn] = {}
        for m in ['dice_score', 'iou_score', 'precision', 'recall', 'f1_score']:
            vals = [x[m] for x in cm]
            summary['by_class'][cn][m] = {
                'mean': float(np.mean(vals)),
                'std': float(np.std(vals)),
                'count': len(vals),
            }
        all_flat.extend(cm)

    for m in ['dice_score', 'iou_score', 'precision', 'recall', 'f1_score']:
        vals = [x[m] for x in all_flat]
        summary['overall'][m] = {
            'mean': float(np.mean(vals)),
            'std': float(np.std(vals)),
        }

    with open(os.path.join(output_folder, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    # Print
    total = len(results_df)
    print(f"\n{'='*70}")
    for cn in class_order:
        if cn not in summary['by_class']:
            continue
        s = summary['by_class'][cn]
        print(f"\n{cn.upper().replace('_', ' ')}:  (n={s['dice_score']['count']})")
        print(f"  Dice:      {s['dice_score']['mean']:.3f} +/- {s['dice_score']['std']:.3f}")
        print(f"  IoU:       {s['iou_score']['mean']:.3f} +/- {s['iou_score']['std']:.3f}")
        print(f"  Precision: {s['precision']['mean']:.3f} +/- {s['precision']['std']:.3f}")
        print(f"  Recall:    {s['recall']['mean']:.3f} +/- {s['recall']['std']:.3f}")
        print(f"  F1:        {s['f1_score']['mean']:.3f} +/- {s['f1_score']['std']:.3f}")

    o = summary['overall']
    print(f"\n{'='*70}")
    print(f"OVERALL ({total} samples):")
    print(f"  Dice:      {o['dice_score']['mean']:.3f} +/- {o['dice_score']['std']:.3f}")
    print(f"  IoU:       {o['iou_score']['mean']:.3f} +/- {o['iou_score']['std']:.3f}")
    print(f"  Precision: {o['precision']['mean']:.3f} +/- {o['precision']['std']:.3f}")
    print(f"  Recall:    {o['recall']['mean']:.3f} +/- {o['recall']['std']:.3f}")
    print(f"  F1:        {o['f1_score']['mean']:.3f} +/- {o['f1_score']['std']:.3f}")
    print(f"{'='*70}")

    # LaTeX table
    latex = generate_latex_table(summary, total)
    tex_path = os.path.join(output_folder, 'results_table.tex')
    with open(tex_path, 'w') as f:
        f.write(latex)
    print(f"\nLaTeX table saved: {tex_path}")

    # Training curves plot
    try:
        history_path = os.path.join(output_folder, 'training_history.json')
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                history = json.load(f)
            plot_training_curves(history, output_folder)
    except Exception as e:
        print(f"  (Could not plot training curves: {e})")

    return results_df, summary


def generate_latex_table(summary, total_count):
    class_order = ['glioma', 'meningioma', 'pituitary', 'non_tumor']
    lines = [
        r"\begin{table*}[t]",
        r"    \centering",
        r"    \caption{U-Net segmentation performance on the held-out test set.}",
        r"    \label{tab:unet_segmentation}",
        r"    \begin{tabular}{l c c c c c c}",
        r"        \toprule",
        r"        \textbf{Tumor Type} & \textbf{Dice Score} & \textbf{IoU Score} "
        r"& \textbf{Precision} & \textbf{Recall} & \textbf{F1 Score} "
        r"& \textbf{Samples} \\",
        r"        \midrule",
    ]
    for cn in class_order:
        if cn not in summary['by_class']:
            continue
        s = summary['by_class'][cn]
        name = 'Non-Tumor' if cn == 'non_tumor' else cn.replace('_', ' ').title()
        row = f"        {name}"
        for m in ['dice_score', 'iou_score', 'precision', 'recall', 'f1_score']:
            row += f" & ${s[m]['mean']:.3f} \\pm {s[m]['std']:.3f}$"
        row += f" & {s['dice_score']['count']:,} \\\\"
        lines.append(row)

    lines.append(r"        \midrule")
    o = summary['overall']
    row = r"        \textbf{Overall}"
    for m in ['dice_score', 'iou_score', 'precision', 'recall', 'f1_score']:
        row += f" & $\\mathbf{{{o[m]['mean']:.3f} \\pm {o[m]['std']:.3f}}}$"
    row += f" & \\textbf{{{total_count:,}}} \\\\"
    lines.append(row)
    lines.extend([r"        \bottomrule", r"    \end{tabular}", r"\end{table*}"])
    return "\n".join(lines)


def plot_training_curves(history, output_folder):
    """Save training curves plot."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    epochs = range(1, len(history['train_losses']) + 1)

    axes[0].plot(epochs, history['train_losses'], label='Train')
    axes[0].plot(epochs, history['val_losses'], label='Val')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True)

    dice = [m['dice_score'] for m in history['val_metrics']]
    axes[1].plot(epochs, dice, color='green')
    axes[1].set_title('Val Dice')
    axes[1].set_xlabel('Epoch')
    axes[1].grid(True)

    iou = [m['iou_score'] for m in history['val_metrics']]
    axes[2].plot(epochs, iou, color='orange')
    axes[2].set_title('Val IoU')
    axes[2].set_xlabel('Epoch')
    axes[2].grid(True)

    plt.tight_layout()
    plot_path = os.path.join(output_folder, 'training_curves.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Training curves saved: {plot_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print("=" * 70)
    print("U-Net Brain Tumor Segmentation — Train + Evaluate")
    print("=" * 70)
    print(f"  Dataset:       {DATASET_FOLDER}")
    print(f"  Output:        {OUTPUT_FOLDER}")
    print(f"  Architecture:  U-Net (ConvTranspose2d, no bilinear)")
    print(f"  Image size:    {IMAGE_SIZE}")
    print(f"  Batch size:    {BATCH_SIZE}")
    print(f"  Epochs:        {NUM_EPOCHS}")
    print(f"  LR:            {LEARNING_RATE}")
    print(f"  Class weights: {CLASS_WEIGHTS}")
    print()

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    model_dir = os.path.join(OUTPUT_FOLDER, "model")
    results_dir = os.path.join(OUTPUT_FOLDER, "results")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()

    # Step 1: Split (same seed as DeepLabV3 v2)
    print("STEP 1: Creating data split...")
    splits = create_split(DATASET_FOLDER)
    split_path = os.path.join(OUTPUT_FOLDER, 'split.json')
    with open(split_path, 'w') as f:
        json.dump(splits, f, indent=2)
    print(f"  Split saved: {split_path}\n")

    # Step 2: Datasets
    print("STEP 2: Creating datasets...")
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    train_ids = flatten_ids(splits, 'train')
    val_ids = flatten_ids(splits, 'val')

    train_dataset = BrainTumorDataset(
        DATASET_FOLDER, sample_ids=train_ids, transform=transform, augment=True
    )
    val_dataset = BrainTumorDataset(
        DATASET_FOLDER, sample_ids=val_ids, transform=transform, augment=False
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    print(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)}\n")

    # Step 3: Train
    print("STEP 3: Training...")
    trainer = Trainer(device)
    trainer.train(train_loader, val_loader, model_dir)

    # Save training history
    history = {
        'train_losses': trainer.train_losses,
        'val_losses': trainer.val_losses,
        'val_metrics': trainer.val_metrics_history,
        'best_dice': trainer.best_dice,
    }
    with open(os.path.join(results_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # Step 4: Evaluate
    print("\nSTEP 4: Evaluating on test set...")
    best_model_path = os.path.join(model_dir, 'best_model.pth')
    evaluate_test_set(
        best_model_path, DATASET_FOLDER, splits['test'], results_dir, device
    )

    print("\n" + "=" * 70)
    print("ALL DONE — output files:")
    print(f"  {model_dir}/best_model.pth")
    print(f"  {model_dir}/checkpoint_epoch*.pth")
    print(f"  {results_dir}/test_results.csv")
    print(f"  {results_dir}/summary.json")
    print(f"  {results_dir}/results_table.tex")
    print(f"  {results_dir}/training_history.json")
    print(f"  {results_dir}/training_curves.png")
    print(f"  {split_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
