"""Run configuration for ML-QSAR Studio."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List

MODEL_CHOICES = [
    "RandomForest", "XGBoost", "LightGBM", "GradientBoosting", "HistGB", "ExtraTrees",
    "SVM", "KNN", "MLP", "ElasticNet", "PLS", "Ridge", "Stacking",
]
FP_CHOICES = ["ECFP4", "ECFP6", "FCFP4", "FCFP6", "MACCS", "RDKIT", "AtomPair", "Torsion",
              "Avalon", "EState", "Pattern", "Layered"]
AD_METHODS = ["similarity", "leverage", "both"]
ACTIVITY_TYPES = ["IC50", "Ki", "EC50", "Kd"]
UNIT_FACTORS_TO_NM = {"nM": 1.0, "uM": 1e3, "pM": 1e-3, "mM": 1e6, "M": 1e9}
TASKS = ["both", "regression", "classification"]


@dataclass
class QSARConfig:
    # Project
    output_dir: str = ""
    data_source: str = "chembl"          # "chembl" or "file"
    target_chembl_id: str = ""
    input_file: str = ""                 # CSV / TSV / XLSX with a SMILES column
    standard_type: str = "IC50"          # IC50 / Ki / EC50 / Kd
    standard_units: str = "nM"           # units of the value column in a user file

    # Task and activity-class thresholds (user input)
    task: str = "both"                   # regression / classification / both
    active_nM: float = 1000.0            # active if activity value <= this
    inactive_nM: float = 10000.0         # inactive if activity value >= this

    # Split / reproducibility
    test_size: float = 0.2
    seed: int = 42

    # Features: options chosen inside each category (empty list = category off)
    desc_1d: List[str] = field(default_factory=lambda: ["constitutional", "fragments"])
    desc_2d: List[str] = field(default_factory=lambda: ["rdkit2d", "autocorr2d"])
    desc_3d: List[str] = field(default_factory=lambda: ["shape", "autocorr3d", "rdf", "morse",
                                                        "whim", "usrcat"])
    fp_types: List[str] = field(default_factory=lambda: ["ECFP4", "ECFP6", "FCFP4", "FCFP6",
                                                         "MACCS", "RDKIT", "AtomPair", "Torsion"])
    pharm: List[str] = field(default_factory=lambda: ["erg", "pharm2d", "counts"])
    fp_nbits: int = 1024
    # Feature sets to test, e.g. ["2D", "FP", "1D+2D+FP"]. Empty = the default selection.
    feature_sets: List[str] = field(default_factory=list)

    # Models
    enabled_models: List[str] = field(default_factory=lambda: list(MODEL_CHOICES))

    # Tuning / validation
    n_trials: int = 0                    # Optuna trials for the finalists (0 = off)
    n_folds: int = 5
    n_scramble: int = 20                 # Y-randomization repetitions (0 = off)
    ad_method: str = "similarity"        # applicability domain: similarity / leverage / both
    use_gpu: bool = True                 # use a CUDA GPU when one is detected

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if not self.output_dir:
            raise ValueError("Output directory is required.")
        if self.data_source == "chembl" and not self.target_chembl_id.strip():
            raise ValueError("A ChEMBL target ID is required (for example CHEMBL203).")
        if self.data_source == "file" and not self.input_file:
            raise ValueError("Select an input data file.")
        if self.active_nM <= 0 or self.inactive_nM <= 0:
            raise ValueError("Active and inactive thresholds must be greater than zero.")
        if self.active_nM > self.inactive_nM:
            raise ValueError("The active threshold must be less than or equal to the "
                             "inactive threshold (lower value = more potent).")
        if not 0.05 <= self.test_size <= 0.5:
            raise ValueError("Test size must be between 0.05 and 0.5.")
        if not (self.desc_1d or self.desc_2d or self.desc_3d or self.fp_types or self.pharm):
            raise ValueError("Enable at least one feature category.")
        if self.ad_method not in AD_METHODS:
            raise ValueError(f"Unknown applicability-domain method: {self.ad_method}")
        if self.task not in TASKS:
            raise ValueError(f"Unknown task: {self.task}")
        if not [m for m in self.enabled_models if m != "Stacking"]:
            raise ValueError("Select at least one model other than Stacking.")
