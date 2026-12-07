"""Command-line use (no window):

    python -m qsar_gui.cli --input data.csv --out results
    python -m qsar_gui.cli --chembl CHEMBL203 --type IC50 --out results --active 1000 --inactive 10000
    python -m qsar_gui.cli --predict results/best_model.pkl --smiles new.smi
"""
from __future__ import annotations

import argparse
import os

from .backend.config import FP_CHOICES, MODEL_CHOICES, QSARConfig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="qsar_gui.cli", description="ML-QSAR Studio (command line)")
    ap.add_argument("--chembl", help="ChEMBL target ID, e.g. CHEMBL203")
    ap.add_argument("--input", help="your own data file (CSV / TSV / XLSX) with a 'smiles' column")
    ap.add_argument("--type", default="IC50", help="activity type: IC50, Ki, EC50, Kd")
    ap.add_argument("--units", default="nM", help="units of the value column in --input")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--task", default="both", choices=["both", "regression", "classification"])
    ap.add_argument("--active", type=float, default=1000.0, help="active if value <= this (nM)")
    ap.add_argument("--inactive", type=float, default=10000.0, help="inactive if value >= this (nM)")
    ap.add_argument("--models", default=",".join(MODEL_CHOICES))
    ap.add_argument("--d1", default=None, help="1D options, comma separated ('' = off)")
    ap.add_argument("--d2", default=None, help="2D options ('' = off)")
    ap.add_argument("--d3", default=None, help="3D options ('' = off)")
    ap.add_argument("--fp", default=None, help="fingerprint types ('' = off); choices: " + ",".join(FP_CHOICES))
    ap.add_argument("--ph", default=None, help="pharmacophore options ('' = off)")
    ap.add_argument("--sets", default="", help="feature sets to test, e.g. 2D,FP,1D+2D+FP (default: automatic)")
    ap.add_argument("--ad", default="similarity", choices=["similarity", "leverage", "both"],
                    help="applicability-domain method")
    ap.add_argument("--trials", type=int, default=0, help="Optuna trials for the finalists")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--yrand", "--scramble", dest="scramble", type=int, default=20,
                    help="Y-randomization runs (0 = off)")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--predict", help="path to best_model.pkl (prediction mode)")
    ap.add_argument("--smiles", help="file with SMILES to predict (one per line, or CSV with 'smiles')")
    a = ap.parse_args(argv)

    if a.predict:
        from .backend.data import read_table
        from .backend.predictor import predict_from_smiles
        if not a.smiles:
            ap.error("--predict needs --smiles")
        df = read_table(a.smiles)
        col = next((c for c in df.columns if str(c).lower() == "smiles"), df.columns[0])
        res = predict_from_smiles(a.predict, df[col].astype(str).tolist())
        out = os.path.join(os.path.dirname(os.path.abspath(a.predict)), "predictions.csv")
        res.to_csv(out, index=False)
        print(res.head(20).to_string(index=False))
        print("Saved:", out)
        return 0

    if not a.out or not (a.chembl or a.input):
        ap.error("training needs --out and one of --chembl / --input")
    cfg = QSARConfig(
        output_dir=a.out, data_source="file" if a.input else "chembl",
        target_chembl_id=a.chembl or "", input_file=a.input or "",
        standard_type=a.type, standard_units=a.units, task=a.task,
        active_nM=a.active, inactive_nM=a.inactive, test_size=a.test_size, seed=a.seed,
        feature_sets=[x for x in a.sets.split(",") if x], ad_method=a.ad, enabled_models=[x for x in a.models.split(",") if x],
        n_trials=a.trials, n_folds=a.folds, n_scramble=a.scramble, use_gpu=not a.no_gpu)
    for attr, val in (("desc_1d", a.d1), ("desc_2d", a.d2), ("desc_3d", a.d3),
                      ("fp_types", a.fp), ("pharm", a.ph)):
        if val is not None:
            setattr(cfg, attr, [x for x in val.split(",") if x])
    from .backend.pipeline_runner import run_pipeline
    run_pipeline(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
