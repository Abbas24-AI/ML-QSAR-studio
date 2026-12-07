# ML-QSAR Studio

Automated machine-learning QSAR for drug discovery: build, validate and apply activity models from a ChEMBL target or your own data file, through a PyQt6 desktop interface.

Developed by Dr. Abbas Khan, Sunway Biofunctional Molecules Discovery Centre (SBMDC), Faculty of Medical & Life Sciences, Sunway University, Malaysia.

## Install and run

```bash
conda create -n mlqsar python=3.11 -y
conda activate mlqsar
pip install -r requirements.txt
python -m qsar_gui
```

## What it does

- Data from ChEMBL (REST API) or from your own CSV / TSV / XLSX file
- User-defined active / inactive thresholds; regression, classification or both
- Curation: salt stripping, canonical SMILES, replicate merging
- Five feature categories with selectable options: 1D and 2D descriptors (full RDKit set, autocorrelations), 3D descriptors (shape, RDF, MoRSE, WHIM, GETAWAY, USR), twelve fingerprints, and pharmacophore features (ErG, 2D pharmacophore fingerprint); tested alone and in combination
- Thirteen algorithms including a stacking ensemble; optional Optuna tuning
- Scaffold split, leakage-free pipelines, model selection by cross-validation
- Y-randomization test with cRp2 and a PASSED / NOT PASSED verdict
- Applicability domain by similarity, leverage (Williams plot) or both; every compound labelled IN or OUT
- Conformal prediction intervals
- Up to 15 figures saved as 300 dpi PNG
- NVIDIA GPU acceleration for XGBoost / LightGBM with automatic CPU fallback
- Prediction for new SMILES with interval, class and IN / OUT domain label
- Command line: `python -m qsar_gui.cli --help`

The full instructions are in [MANUAL.md](MANUAL.md) and in the **Manual** tab of the application.

## Layout

```
qsar_gui/
  app.py, cli.py
  backend/  config, data, features, models, validation, figures, pipeline, predictor, gpu
  ui/       main_window, worker, theme, resources
  assets/   Sunway University logos
tests/      test_pipeline.py
```


## Versioned release and license

Version 2.1.0. Original project software is distributed under the MIT license; see LICENSE and THIRD_PARTY_NOTICES.md. Canonical package directory: qsar_gui/. Start with `python -m qsar_gui` from the extracted source root after installing requirements.txt. Public release: https://github.com/Abbas24-AI/ML-QSAR-studio/releases/tag/v2.1.0. Project page: https://khanslab.io/ml-qsar-studio.html.

The release provides source code, not a standalone installer. The six-target manuscript benchmark used additional study scripts for training-derived thresholds and exact balancing; these are not automatic GUI features. The benchmark evaluates predictions, not clinical use, prospective accuracy or usability. See RELEASE_NOTES.md for validation scope.
