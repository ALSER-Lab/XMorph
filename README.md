# XMorph: Explainable Brain Tumor Analysis Via LLM-Assisted Hybrid Deep Intelligence

<p align="center">
  <a href="https://www.gsu.edu/"><img src="https://raw.githubusercontent.com/amir-sbg/FlexSplat/main/docs/logos/georgia-state.png" height="52" alt="Georgia State University"></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://alserlab.github.io/"><img src="https://alserlab.github.io/assets/img/logo/AlserLabHeaderLogo.png" height="52" alt="ALSER Lab"></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://trendscenter.org/"><img src="https://user-images.githubusercontent.com/2123095/133630259-6973616c-2134-4a56-9ace-7d9618126713.png" height="65" alt="TReNDS Center"></a>
</p>

<p align="center">
  <strong>Sepehr Salem Ghahfarokhi</strong> · M. Moein Esfahani · Raj Sunderraman · Vince Calhoun · Mohammed Alser
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2602.21178"><img src="https://img.shields.io/badge/arXiv-2602.21178-b31b1b" alt="arXiv 2602.21178"></a>
  <a href="https://doi.org/10.5281/zenodo.25781988"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25781988-1682d4" alt="XMorph software DOI"></a>
  <img src="https://img.shields.io/badge/ICCABS_2026-Best_Student_Paper_Award-b8860b" alt="ICCABS 2026 Best Student Paper Award">
  <img src="https://img.shields.io/badge/Python-3.12-3776ab" alt="Python 3.12">
  <img src="https://img.shields.io/badge/status-research_preview-475569" alt="Research preview">
</p>

<p align="center">
  <strong><a href="https://sepehrsalem93-xmorph-public-demoapp-development-zsghp3.streamlit.app/">Try the interactive demo</a></strong> ·
  <strong><a href="docs/XMorph.mp4">Project video (24 s)</a></strong> ·
  <a href="https://arxiv.org/pdf/2602.21178">Paper PDF</a> ·
  <a href="CITATION.cff">Citation</a> ·
  <a href="VALIDATION.md">Validation notes</a> ·
  <a href="https://github.com/ALSER-Lab/XMorph/tree/539d008b76b08781b5614cbfcbf77ac55d43bc9c/Script">Historical notebooks</a>
</p>

How does an irregular tumor boundary affect shape measurements? In the online demo, move the slider to change a synthetic contour and compare its normalized and information-weighted representations (IWBN). Download all 36 measurements as a CSV.

The local tools also support segmented MRI slices and three-class classifier training with patient-held-out folds.

**Reproducibility.** Sepehr Salem Ghahfarokhi, first author of the XMorph paper, reports reproducing the published results in his own runs. The [validation notes](VALIDATION.md) describe the checks documented for this preview. The public boundary demo uses synthetic data and does not test classification performance.

**Research only.** This preview includes neither patient data nor pretrained tumor models. A three-class model assumes a tumor is present and cannot screen for cancer.

## XMorph architecture

![The MRI feeds DeepLabV3 and ResNet-50 in parallel. XGBoost classifies the combined features. Grad-CAM++ and an LLM provide visual and textual explanations.](docs/architecture.png)

[Open the full-resolution architecture figure (PDF)](docs/architecture.pdf)

[Watch the 24-second walkthrough](docs/XMorph.mp4) to see a synthetic contour become a radial signal and follow both feature paths through the [published framework](https://arxiv.org/abs/2602.21178).

## Run the local demo

Use Python 3.12 from this directory. The synthetic example works offline after installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-v2.txt pytest
python -m pytest -q tests/test_pipeline.py
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open http://localhost:8501. Adjust contour irregularity or supply a de-identified 8-bit grayscale PNG and a registered binary mask (0/1 or 0/255). Model scores appear only for supplied inputs when configured. Use one connected region away from the image edges. The longest contour can disagree with a centroid derived from multiple regions. Do not expose the service publicly with private images.

For Docker, build with `docker build -t xmorph-preview .` and use `docker run --rm -p 127.0.0.1:8501:8501 xmorph-preview`. The image covers the CPU feature demo. A [notebook](notebooks/Boundary.ipynb) is also included.

## Prepare a local research cohort

For the [Cheng Figshare data](https://doi.org/10.6084/m9.figshare.1512427.v8), obtain authorized MATLAB v7.3 files and run:

```bash
python -m xmorph.figshare /path/to/extracted/files data
```

Conversion transposes HDF5 arrays, scales each image to 8-bit by its own range, and assigns local group codes from PID. Convert the entire cohort together. Do not merge independently assigned codes. This preprocessing can change intensity features. The output directory must be new.

Alternatively provide data/patients.csv and data/CLASS/ID_image.png with matching ID_mask.png. Use a stable pseudonymous patient_id across **all** images of the same person. Verify identifiers against the source. A filename or slice number is not a patient ID.

```csv
class_name,sample_id,patient_id
glioma,001,P01
glioma,002,P01
meningioma,001,P02
pituitary,001,P03
```

The example only illustrates the schema. Each class needs at least as many patients as folds and representation in every partition. Optional non_tumor images without masks are used only for segmentation. Include all intended samples in the manifest.

## Evaluate, refit and predict

```bash
python -m xmorph.model data runs/radiomics
XMORPH_MODEL=runs/radiomics python -m streamlit run app.py --server.address 127.0.0.1
```

Each new output directory contains features.csv, out-of-fold probabilities and patient assignments in oof.csv, metrics.json, and a final XGBoost model.json refit on all eligible cases. Metrics are image-level, with patients held out. Keep all outputs private. The final refit must be evaluated on separate data before reporting further results.

For optional deep features install matching PyTorch and torchvision builds for the machine. The first run downloads ImageNet ResNet50 weights. Use `python -m xmorph.model data runs/fusion --fusion`; train-fold PCA is refit for each fold. The final projection is saved as projection.npz. Set XMORPH_MODEL to runs/fusion for inference.

## Optional segmentation

From the repository root on a configured GPU machine, run one of:
```bash
python -m xmorph.train
python -m xmorph.train_v2
python -m xmorph.train_unet
```

These adapt the lab's ResNet50, ResNet101 and U-Net experiments. Data defaults to data/ (override XMORPH_DATA). Use a fresh working directory for each run to avoid overwriting runs/. Set XMORPH_SEG to a trusted v2 ResNet101 state dictionary or compatible weights-only checkpoint for the automatic mask option. Other backbones are unsupported by the demo. Never load untrusted weights.

## Citation and license

**XMorph software on Zenodo**

- [All versions](https://doi.org/10.5281/zenodo.25781988)
- [Archived release 10.5281/zenodo.25781989](https://doi.org/10.5281/zenodo.25781989)

Please cite the paper listed in [CITATION.cff](CITATION.cff) and identify the commit you used.

The [MIT License](LICENSE) covers original XMorph source code in `xmorph/`, `app.py`, `public_demo/app.py`, and `tests/`. This grant excludes archived notebooks, third-party code, datasets, model weights, logos, figures, and publications. Their respective terms apply.

XMorph is a research prototype. It has not been validated for clinical diagnosis.
