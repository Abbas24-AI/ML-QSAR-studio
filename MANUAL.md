# ML-QSAR Studio - User Manual

Version 2.1.0. Developed by Dr. Abbas Khan, Sunway Biofunctional Molecules Discovery Centre (SBMDC), Faculty of Medical & Life Sciences, Sunway University, Malaysia.

ML-QSAR Studio builds a machine-learning model that relates chemical structure to biological activity (a QSAR model), checks how far the model can be trusted, and uses it to predict the activity of new molecules. You work through six tabs from left to right. No programming is needed.

---

## 1. Installation

You need Python 3.10 or newer. A conda environment is the easiest route.

```bash
conda create -n mlqsar python=3.11 -y
conda activate mlqsar
cd AutoML_QSAR
pip install -r requirements.txt
```

Start the application from the `AutoML_QSAR` folder:

```bash
python -m qsar_gui
```

On macOS, XGBoost and LightGBM need the OpenMP library. If they fail to import, run `brew install libomp` once (or `conda install -c conda-forge libomp`).

---

## 2. Quick start (five minutes)

1. Open the **1 Data** tab. Choose **My own data file** and select a CSV with a `smiles` column and an `IC50` column, or keep **ChEMBL target** and type a target ID such as `CHEMBL203`.
2. Set the two thresholds: **Active if at or below** (default 1000 nM) and **Inactive if at or above** (default 10000 nM).
3. Choose an **Output folder**.
4. Open **4 Train** and press **Start training**.
5. When training finishes, the **5 Results** tab opens with the best model, the model table and the figures.
6. Open **6 Predict**, paste SMILES, and press **Predict**.

---

## 3. The tabs in detail

### 3.1 Data

**Data source**

| Option | What it does |
|---|---|
| ChEMBL target | Downloads every record of the chosen activity type for the target from the public ChEMBL database. Needs an internet connection. Only exact values (relation "=") with concentration units are kept, and all values are converted to nM. |
| My own data file | Reads your table. Accepted formats: CSV, TSV, TXT, SMI, XLSX. |

**Format of your own file.** One row per measurement. Column names are not case-sensitive.

| Column | Required | Accepted names |
|---|---|---|
| Structure | Yes | `smiles`, `canonical_smiles` |
| Compound name | No | `chembl_id`, `compound_id`, `id`, `name` |
| Activity value | One of these three | `IC50`, `Ki`, `EC50`, `Kd`, `standard_value`, `value`, `activity` |
| p-value | One of these three | `pIC50`, `pKi`, `pEC50`, `pActivity`, `pchembl_value` |
| Class label | One of these three | `label`, `class`, `active`, `activity_class` with `active` / `inactive` or `1` / `0` |

If the file has an activity value, choose its units in **Units of the value column**. If it has only class labels, the program trains a classification model only.

Example:

```
smiles,compound_id,IC50
CC(=O)Nc1ccc(O)cc1,cpd_001,850
c1ccc2[nH]ccc2c1,cpd_002,23000
```

**Active / inactive definition.** These two numbers are your input and decide how compounds are labelled.

- A compound is **active** when its activity value is at or below the active threshold.
- A compound is **inactive** when its activity value is at or above the inactive threshold.
- A compound between the two is **intermediate**. Intermediate compounds are used for the regression model but left out of the classification model, because their class is uncertain.
- Set both thresholds to the same number if you want every compound to be either active or inactive.

Thresholds are always entered in nM. The tab shows the matching p-values: 1000 nM is pIC50 6.0 and 10000 nM is pIC50 5.0.

**Task**

| Task | Model built | Needs |
|---|---|---|
| Both | A regression model for the value and a classification model for the class | See the two rows below |
| Regression only | Predicts pIC50 (or pKi, pEC50, pKd) | At least 30 compounds with values |
| Classification only | Predicts active or inactive | At least 10 active and 10 inactive compounds |

**What the program does to the data.** It removes salts (keeps the largest fragment), writes a canonical SMILES, discards structures that cannot be read, and merges repeated measurements of the same compound into one row using the median. Values outside pIC50 2 to 12 are discarded.

### 3.2 Features

Features are grouped in five categories. Tick a category to use it and tick the options inside it. Untick the category box to switch the whole category off.

| Category | Options | Columns |
|---|---|---|
| **1D descriptors** | Constitutional: molecular weights, atom counts by element, bond counts by type, ring counts, H-bond donors and acceptors, rotatable bonds, stereocentres, formal charge | 46 |
| | Functional-group counts: the RDKit `fr_` descriptors | 85 |
| **2D descriptors** | RDKit 2D: logP, molar refractivity, TPSA, QED, connectivity (Chi) and kappa indices, Balaban J, Bertz CT, EState indices, VSA descriptors, BCUT | about 109 |
| | 2D autocorrelation: Moreau-Broto, Moran and Geary | 192 |
| **3D descriptors** | Shape: principal moments of inertia, NPR, asphericity, eccentricity, radius of gyration, spherocity, plane of best fit | 11 |
| | 3D autocorrelation | 80 |
| | RDF (radial distribution function) | 210 |
| | 3D-MoRSE | 224 |
| | WHIM | 114 |
| | GETAWAY | 273 |
| | USR shape moments | 12 |
| | USRCAT (shape plus pharmacophore atom types) | 60 |
| **Fingerprints** | ECFP4, ECFP6, FCFP4, FCFP6, RDKit path, atom pair, topological torsion, Avalon, pattern, layered | 1024 each (adjustable) |
| | MACCS keys | 167 |
| | EState atom-type counts | 79 |
| **Pharmacophore** | ErG (extended reduced graph) | 315 |
| | 2D pharmacophore fingerprint: 2- and 3-point pharmacophores over donor, acceptor, aromatic, hydrophobe and charged features with three topological-distance bins | 1575 |
| | Pharmacophore feature counts | 8 |

All 3D descriptors are computed from one conformer per molecule (ETKDG embedding, MMFF94 optimisation, fixed seed). The exact number of RDKit 2D descriptors depends on the RDKit version.

**Feature sets to test.** The list on the right decides which matrices the models are trained on. It offers:

- each category alone: `1D`, `2D`, `3D`, `FP`, `PH`;
- descriptor combinations: `1D+2D`, `2D+3D`, `1D+2D+3D` (all descriptors);
- descriptors plus fingerprints: `1D+FP`, `2D+FP`, `3D+FP`, `1D+2D+FP`, `1D+2D+3D+FP`;
- pharmacophore combinations: `FP+PH`, `2D+PH`, `1D+2D+3D+PH`;
- everything combined: `1D+2D+3D+FP+PH`.

**Recommended** ticks ten sets (every single category, all descriptors, descriptors plus fingerprints, fingerprints plus pharmacophore, and everything). **All** ticks every set; **Singles only** ticks the five categories. Run time grows with the number of feature sets times the number of models.

Matrices wider than 500 columns are reduced to the 500 columns most related to the activity. This filter is fitted on the training data only, inside each cross-validation fold.

### 3.3 Models

Thirteen algorithms are available: Random Forest, XGBoost, LightGBM, Gradient Boosting, Histogram Gradient Boosting, Extra Trees, SVM, KNN, MLP (neural network), ElasticNet, PLS, Ridge and a Stacking ensemble of the three best models. For classification, ElasticNet and PLS are skipped and Ridge runs as logistic regression. **Fast set** selects six models for a quicker run.

| Setting | Meaning | Default |
|---|---|---|
| Cross-validation folds | Number of folds used on the training set to compare models | 5 |
| Test-set fraction | Share of compounds held out by the scaffold split | 0.20 |
| Optuna trials | Hyper-parameter search for the three best candidates. 0 switches tuning off. 20 to 50 is a reasonable range. | 0 |
| Y-randomization runs | Number of control models trained on shuffled activities. 0 switches the test off. Use 20 or more for a report. | 20 |
| Applicability domain by | How a compound is called IN or OUT of the domain: structural similarity, leverage, or both (see section 4) | Similarity |
| Random seed | Fixes the split and the models so that a run can be repeated | 42 |
| Use an NVIDIA GPU | See section 5 | On |

### 3.4 Train

Press **Start training**. The progress bar and the log show each step and each model's score as it finishes. **Cancel** stops after the model that is currently running. **Open output folder** shows the files.

Run time depends on the number of feature sets and models. For about 600 compounds with the recommended ten feature sets, all thirteen models and 20 Y-randomization runs, a test run took 50 minutes on a 2-core machine; a laptop with 8 or more cores is several times faster. Y-randomization of a Stacking model is the slowest single step. To shorten a run, tick fewer feature sets, use **Fast set**, or switch off 3D descriptors.

### 3.5 Results

The top panel summarises the selected models, the **Y-randomization verdict** (PASSED or NOT PASSED) and the number of test compounds **IN** and **OUT** of the applicability domain. The drop-down list above the table switches between: all regression models, all classification models, the IN / OUT call for every training and test compound, the individual Y-randomization runs, and the test-set predictions. The figure viewer shows each saved figure. **Load results from a folder** reopens an earlier run.

### 3.6 Predict

1. Select `best_model.pkl` from a training run (it is filled in automatically after training).
2. Paste SMILES, one per line, optionally followed by a name, or press **Load SMILES file**.
3. Press **Predict**. The table is also saved as `predictions.csv` next to the model.

| Column | Meaning |
|---|---|
| `pred_pIC50` | Predicted p-value (higher means more potent) |
| `pred_value_nM` | The same prediction converted to nM |
| `PI90_low`, `PI90_high` | 90% prediction interval for the p-value |
| `class_from_value` | Active, intermediate or inactive, from the predicted value and your thresholds |
| `prob_active`, `class_from_classifier` | Output of the classification model, if one was trained |
| `similarity_to_training` | Mean Tanimoto similarity to the 5 most similar training compounds (0 to 1) |
| `leverage` | Leverage of the molecule in the model's descriptor space |
| `domain` | **IN** or **OUT** of the applicability domain. OUT means the molecule is unlike the training compounds, so the prediction is less reliable |
| `valid` | False means the SMILES could not be read |

---

## 4. How the model is validated

| Check | What is done | How to read it |
|---|---|---|
| Scaffold split | Compounds are grouped by Bemis-Murcko scaffold; whole groups go to either training or test. | The test set contains scaffolds the model has not seen, so the test score is a realistic estimate for new chemistry. |
| Leakage-free preprocessing | Imputation, removal of constant columns, scaling and feature filtering are fitted on the training data only, inside each cross-validation fold. | Scores are not inflated by information from the test set. |
| Model selection | The best model is chosen by cross-validation on the training set. | The test set is used once, to report the chosen model. |
| Y-randomization | See section 4.1. | PASSED or NOT PASSED. |
| Applicability domain | See section 4.2. | Every compound is labelled IN or OUT. |
| Conformal prediction interval | A 90% interval is derived from cross-validated errors on the training set. | Coverage is about 90% for compounds similar to the training set. It is usually lower on a scaffold-split test set, because those compounds are deliberately different. A wide interval means uncertain predictions. |

### 4.1 Y-randomization

The activities are shuffled at random and the selected model is refitted, with the same settings, on the shuffled data. This is repeated for the chosen number of runs. For every run the program records the fitted score (R2 on the training set) and the cross-validated score, and the correlation between the shuffled and the original activities.

| Output | Meaning | Pass criterion |
|---|---|---|
| Randomized mean and maximum | Cross-validated score of the shuffled models | The maximum must be below the real cross-validated score |
| cRp2 (regression) | Roy's corrected R2: R x sqrt(R2 - mean R2 of the shuffled models) | Above 0.5 |
| p | Share of shuffled models that reach the real score, (k + 1) / (n + 1) | With 20 runs the smallest possible value is 0.048 |
| Verdict | PASSED or NOT PASSED | Both criteria met |

A model that passes has learned a real structure-activity relationship. A model that fails fits noise as well as it fits the data and should not be used. Files: `y_randomization.csv`, `figures/05_y_randomization.png` (and the classification equivalents).

### 4.2 Applicability domain: IN or OUT

Every training compound, test compound and new prediction is labelled **IN** or **OUT**. Two definitions are computed, and the setting on the Models tab decides which one gives the final label.

| Method | How it is computed | IN when |
|---|---|---|
| Structural similarity | Mean Tanimoto distance (ECFP4) to the 5 most similar training compounds | The distance is not above the 95th percentile of the same distance among training compounds |
| Leverage | Leverage h in the model's descriptor space (leading principal components of the preprocessed training matrix) | h is not above the warning leverage h* = 3 (p + 1) / n |
| Both | The two methods together | IN by both methods |

The **Williams plot** (`figures/06b_williams_plot.png`) shows standardized residuals against leverage, with h* and the plus or minus 3 SD limits. Points beyond h* are structurally influential or outside the domain; points beyond 3 SD are response outliers.

The program also reports the test-set RMSE separately for IN and OUT compounds. A clearly larger error for OUT compounds confirms that the domain is meaningful. `applicability_domain.csv` lists every compound with its similarity, leverage, standardized residual and IN / OUT label.

### 4.3 Metrics

Regression metrics: R2, RMSE and MAE. Classification metrics: ROC-AUC, PR-AUC, balanced accuracy, MCC, F1, sensitivity and specificity.

---

## 5. GPU acceleration

- With an **NVIDIA GPU** and its driver installed, XGBoost and LightGBM train on the GPU. The top-right corner of the window shows the detected GPU.
- LightGBM uses the GPU only if the installed LightGBM build supports it. If a GPU run fails for any reason, the program retries that model on the CPU and writes a line in the log.
- **Apple computers:** XGBoost and LightGBM do not support Apple GPUs. Training uses all CPU cores instead.
- The other algorithms always run on the CPU.
- Untick **Use an NVIDIA GPU** to force CPU training.

---

## 6. Output files

All files are written to the output folder.

| File | Content |
|---|---|
| `raw_data.csv` | Data as downloaded or loaded |
| `curated_data.csv` | One row per unique compound with value, p-value, number of measurements and activity class |
| `features/` | `1D_descriptors.csv`, `2D_descriptors.csv`, `3D_descriptors.csv`, `PH_pharmacophore.csv`, `fingerprints.npy` with `fingerprint_columns.txt` |
| `results_regression.csv`, `results_classification.csv` | Scores of every model on every feature set |
| `test_set_predictions.csv`, `test_set_class_predictions.csv` | Predictions for the held-out test compounds, with the IN / OUT label |
| `applicability_domain.csv` | IN / OUT label, similarity, leverage and standardized residual for every training and test compound |
| `y_randomization.csv`, `y_randomization_classification.csv` | One row per Y-randomization run |
| `best_model.pkl` | The selected models with everything needed for prediction |
| `best_model_meta.json` | Selected models, thresholds and metrics in readable form |
| `enhanced_results.json` | Full record of the run, including settings |
| `run_log.txt` | The training log |
| `figures/` | All figures as 300 dpi PNG files |

**Figures**

| File | Shows |
|---|---|
| `01_activity_distribution.png` | Activity histogram with the active and inactive thresholds and class counts |
| `02_regression_model_comparison_cv.png` | Cross-validated R2 of every model on every feature set |
| `02b_regression_model_comparison_test.png` | Test-set R2 of every model on every feature set |
| `03_observed_vs_predicted.png` | Observed against predicted values for the selected model |
| `04_residuals.png` | Test-set residuals |
| `05_y_randomization.png` | Y-randomization: shuffled models against the real model, with cRp2 and verdict |
| `06_applicability_domain.png` | Similarity to the training set; test compounds marked IN or OUT |
| `06b_williams_plot.png` | Williams plot: standardized residuals against leverage |
| `07_prediction_intervals.png` | 90% prediction intervals on the test set |
| `08_feature_importance.png` | Most important features (when the model provides them) |
| `09_classification_model_comparison_cv.png` | Cross-validated ROC-AUC of every classifier |
| `10_classification_roc_pr.png` | ROC and precision-recall curves on the test set |
| `11_classification_confusion_matrix.png` | Confusion matrix on the test set |
| `12_classification_y_randomization.png` | Y-randomization for the classifier |
| `13_classification_feature_importance.png` | Most important features for the classifier |

---

## 7. Command line (optional)

The same pipeline runs without the window.

```bash
# train from your own file
python -m qsar_gui.cli --input data.csv --out results --active 1000 --inactive 10000

# train from ChEMBL
python -m qsar_gui.cli --chembl CHEMBL203 --type IC50 --out results

# choose feature options, feature sets, domain method and Y-randomization runs
python -m qsar_gui.cli --input data.csv --out results \
    --d3 shape,whim --fp ECFP4,MACCS,AtomPair --ph erg,pharm2d \
    --sets 2D,FP,PH,1D+2D+FP,FP+PH --ad both --yrand 50

# predict
python -m qsar_gui.cli --predict results/best_model.pkl --smiles new_molecules.smi
```

Run `python -m qsar_gui.cli --help` for all options. An empty value switches a category off, for example `--d3 ""`.

---

## 8. Troubleshooting

| Problem | Cause and solution |
|---|---|
| "Could not reach ChEMBL" | No internet connection, or ChEMBL is temporarily unavailable. Try again later, or download the data from the ChEMBL website and use **My own data file**. |
| "ChEMBL returned no records" | Check the target ID (it starts with CHEMBL) and the activity type. |
| "The input file needs a column named 'smiles'" | Rename the structure column to `smiles`. |
| "Classification skipped" | Fewer than 10 compounds in one class. Change the thresholds so that both classes have enough compounds. |
| "Regression skipped" | Fewer than 30 compounds have a numeric value. |
| A model shows "skipped" in the log | That algorithm failed on this data set; the others continue. The error is written to the results table. |
| XGBoost or LightGBM cannot be imported on macOS | Run `brew install libomp`. |
| Training is slow | Tick fewer feature sets, untick 3D descriptors, use **Fast set**, deselect Stacking, lower the Y-randomization runs, or set Optuna trials to 0. |
| Y-randomization says NOT PASSED | The model fits shuffled data almost as well as the real data. Use more compounds, fewer or simpler features, or a simpler model. |
| Most new molecules are OUT of domain | They are unlike the training set. Add related compounds to the training data, or treat the predictions as rough estimates. |
| "This model was not made by this version" | The model was made with an earlier version. Retrain with this version. |

---

## 9. Scope and limits

- Predictions are computational estimates for prioritising compounds. They do not replace experiments.
- A model is only as good as its data. Fewer than about 100 compounds, a narrow activity range or very few inactive compounds give weak models.
- Mixing measurements from different assays adds noise; replicate values are merged by their median.
- 3D descriptors come from a single generated conformer, not a bioactive conformation.
- The pharmacophore features are 2D (topological); no 3D pharmacophore alignment is performed.
- Predictions for molecules outside the applicability domain are unreliable.

---

## 10. Building a stand-alone application (optional)

```bash
pip install pyinstaller
pyinstaller --windowed -n ML-QSAR-Studio --add-data "qsar_gui/assets:qsar_gui/assets" --add-data "MANUAL.md:qsar_gui" --collect-all rdkit --collect-all xgboost --collect-all lightgbm qsar_gui/app.py
```

On Windows, replace the colon in `--add-data` with a semicolon. Build on the operating system you want to run on.

---

## 11. Licences of the libraries used

RDKit, scikit-learn, XGBoost, NumPy, pandas, joblib (BSD-3-Clause); LightGBM and Optuna (MIT); Matplotlib (Matplotlib licence); PyQt6 (GPL-3.0 or a commercial licence from Riverbank Computing). Because of PyQt6, distributing the application outside the University requires either releasing it under the GPL or buying a PyQt commercial licence.

## 12. Contact

Dr. Abbas Khan, Sunway Biofunctional Molecules Discovery Centre (SBMDC), Faculty of Medical & Life Sciences, Sunway University, 5 Jalan Universiti, Bandar Sunway, 47500 Selangor, Malaysia.
