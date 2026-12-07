"""Tests for ML-QSAR Studio. Run with:  python -m pytest -q tests"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qsar_gui.backend import data as D                      # noqa: E402
from qsar_gui.backend import features as F                  # noqa: E402
from qsar_gui.backend import validation as V                # noqa: E402
from qsar_gui.backend.config import QSARConfig              # noqa: E402

SMILES = ["CCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1", "CCN(CC)CC", "c1ccc2[nH]ccc2c1",
          "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "O=C(O)c1ccccc1O", "CCOC(=O)c1ccccc1", "CCCCCCO",
          "c1ccncc1", "Cc1ccccc1N", "COc1ccc(CCN)cc1", "CC(=O)Oc1ccccc1C(=O)O", "NCCc1ccc(O)c(O)c1"]


def synthetic(n=120, seed=0):
    """Molecules built from fragments with an activity that depends on structure."""
    rng = np.random.default_rng(seed)
    cores = ["c1ccccc1", "c1ccncc1", "c1ccc2[nH]ccc2c1", "C1CCCCC1", "c1ccoc1", "c1ccsc1",
             "c1ccc2ccccc2c1", "C1CCNCC1"]
    subs = ["C", "CC", "O", "N", "F", "Cl", "C(=O)O", "OC", "C(F)(F)F", "CCN", "C#N", "CCC"]
    rows = []
    while len(rows) < n:
        core = cores[rng.integers(len(cores))]
        k = int(rng.integers(1, 4))
        chosen = [subs[i] for i in rng.integers(len(subs), size=k)]
        smi = core + "".join(f"({s})" if j else s for j, s in enumerate(chosen))
        can, mol = D.standardise_smiles(smi)
        if mol is None:
            continue
        from rdkit.Chem import Descriptors
        p = 5.0 + 0.6 * Descriptors.MolLogP(mol) + 0.01 * Descriptors.TPSA(mol) + rng.normal(0, 0.25)
        rows.append({"smiles": can, "IC50": 10 ** (9 - p)})
    return pd.DataFrame(rows)


def test_unit_conversion_and_thresholds():
    assert D.nm_to_p(1000) == pytest.approx(6.0)
    assert D.p_to_nm(5.0) == pytest.approx(10000)
    assert D.assign_class(6.2, 6, 5) == "active"
    assert D.assign_class(4.9, 6, 5) == "inactive"
    assert D.assign_class(5.5, 6, 5) == "intermediate"


def test_curate_merges_replicates_and_strips_salts():
    df = pd.DataFrame({"compound_id": ["a", "a2", "b", "bad"],
                       "smiles": ["CCO", "OCC", "CCN.Cl", "not_a_smiles"],
                       "value_nM": [100.0, 10000.0, 50000.0, 5.0]})
    cur, summ = D.curate(df, 1000, 10000)
    assert len(cur) == 2 and summ["n_valid_structures"] == 3
    eth = cur[cur.smiles == "CCO"].iloc[0]
    assert eth.n_measurements == 2 and eth.pActivity == pytest.approx(6.0)   # median of 7 and 5
    assert set(cur.smiles) == {"CCO", "CCN"}


def test_user_file_units_and_labels(tmp_path):
    p = tmp_path / "d.csv"
    pd.DataFrame({"SMILES": ["CCO", "CCN"], "IC50": [1.0, 20.0]}).to_csv(p, index=False)
    df, kind = D.load_user_file(str(p), units="uM")
    assert kind == "value" and df.value_nM.tolist() == [1000.0, 20000.0]
    p2 = tmp_path / "l.csv"
    pd.DataFrame({"smiles": ["CCO", "CCN", "CCC"], "class": ["Active", "inactive", "1"]}).to_csv(p2, index=False)
    df2, kind2 = D.load_user_file(str(p2))
    assert kind2 == "label" and df2.label.tolist() == ["active", "inactive", "active"]


def test_chembl_record_parsing():
    recs = [
        {"molecule_chembl_id": "C1", "canonical_smiles": "CCO", "standard_value": "5", "standard_units": "nM", "standard_relation": "="},
        {"molecule_chembl_id": "C2", "canonical_smiles": "CCN", "standard_value": "2", "standard_units": "uM", "standard_relation": "="},
        {"molecule_chembl_id": "C3", "canonical_smiles": "CCC", "standard_value": "9", "standard_units": "nM", "standard_relation": ">"},
        {"molecule_chembl_id": "C4", "canonical_smiles": None, "standard_value": "9", "standard_units": "nM", "standard_relation": "="},
        {"molecule_chembl_id": "C5", "canonical_smiles": "CCCl", "standard_value": "9", "standard_units": "ug.mL-1", "standard_relation": "="},
    ]
    df = D.parse_chembl_activities(recs)
    assert df.compound_id.tolist() == ["C1", "C2"] and df.value_nM.tolist() == [5.0, 2000.0]


def test_features_are_deterministic_and_fixed_width():
    mols = D.mols_from_smiles(SMILES)
    recipe = F.make_recipe(list(F.OPTIONS_1D), list(F.OPTIONS_2D), ["shape", "whim", "usrcat"],
                           ["ECFP4", "FCFP4", "MACCS", "AtomPair", "Torsion", "EState"],
                           list(F.OPTIONS_PH), 512, 1)
    b1, b2 = F.build_blocks(mols, recipe), F.build_blocks(mols[:3], recipe)
    assert set(b1) == {"1D", "2D", "3D", "FP", "PH"}
    for key in b1:                      # same columns and same values whatever the batch
        assert b1[key][0].shape[1] == b2[key][0].shape[1] == len(b1[key][1])
        assert np.allclose(b1[key][0][:3], b2[key][0], equal_nan=True), key
    assert b1["FP"][0].shape[1] == 512 * 4 + 167 + 79
    assert b1["1D"][0].shape[1] == len(F.NAMES_CONST) + len(F.NAMES_FRAG)
    assert b1["3D"][0].shape[1] == 11 + 114 + 60
    X, names = F.assemble(b1, "1D+2D+3D+FP+PH")
    assert X.shape[1] == len(names) == sum(v[0].shape[1] for v in b1.values())


def test_every_feature_option_produces_columns():
    mols = D.mols_from_smiles(SMILES[:5])
    for block in F.BLOCKS:
        for opt in F.OPTIONS[block]:
            r = F.make_recipe([], [], [], [], [], 256, 1)
            r[block] = [opt]
            X, names = F.build_blocks(mols, r)[block]
            assert X.shape[1] == len(names) > 0, (block, opt)
            assert np.isfinite(X).any(), (block, opt)


def test_feature_set_lists():
    assert F.candidate_feature_sets(["2D", "FP"]) == ["2D", "FP", "2D+FP"]
    d = F.default_feature_sets(F.BLOCKS)
    for fs in ("1D", "2D", "3D", "FP", "PH", "1D+2D+3D", "1D+2D+3D+FP", "FP+PH", "1D+2D+3D+FP+PH"):
        assert fs in d
    assert set(d) <= set(F.candidate_feature_sets(F.BLOCKS))


def test_domain_and_y_randomization():
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from qsar_gui.backend import models as M
    df = synthetic(120)
    mols = D.mols_from_smiles(df.smiles.tolist())
    X = F.calc_2d(mols, ["rdkit2d"])[0]
    y = 9 - np.log10(df.IC50.values)
    pipe = M.make_pipeline(Ridge(alpha=1.0), X.shape[1]).fit(X[:90], y[:90])
    for method in ("similarity", "leverage", "both"):
        ad = V.fit_domain(pipe, X[:90], mols[:90], method)
        far = D.mols_from_smiles(["OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"])
        fl = V.domain_flags(pipe, ad, far, F.calc_2d(far, ["rdkit2d"])[0])
        assert fl["domain"][0] == "OUT", method                 # nothing like the training set
        tr = V.domain_flags(pipe, ad, mols[:90], X[:90], train=True)
        assert (tr["domain"] == "IN").mean() > 0.85
    r2 = float(np.corrcoef(y[:90], pipe.predict(X[:90]))[0, 1] ** 2)
    yr = V.y_randomization(pipe, X[:90], y[:90], "r2", KFold(3, shuffle=True, random_state=0),
                           6, 0, r2, 0.6)
    assert yr["n"] == 6 and len(yr["runs"]) == 6 and yr["scrambled_mean"] < 0.3
    assert yr["scrambled_max"] < 0.6 and yr["p_value"] == pytest.approx(1 / 7)
    assert 0.0 <= yr["crp2"] <= 1.0
    # a model that fits shuffled activities as well as the real ones must fail
    bad = V.y_randomization(pipe, X[:90], y[:90], "r2", KFold(3, shuffle=True, random_state=0),
                            4, 0, 0.2, -5.0)
    assert not bad["passed"]


def test_scaffold_split_keeps_scaffolds_apart():
    df = synthetic(150)
    tr, te, how = V.scaffold_split(df.smiles.tolist(), 0.2, 42)
    assert set(tr).isdisjoint(te) and len(tr) + len(te) == len(df)
    if how == "scaffold":
        s_tr = {V.scaffold_of(df.smiles[i]) for i in tr} - {""}
        s_te = {V.scaffold_of(df.smiles[i]) for i in te} - {""}
        assert s_tr.isdisjoint(s_te)


def test_config_validation():
    with pytest.raises(ValueError):
        QSARConfig(output_dir="x", data_source="file", input_file="f.csv", active_nM=5000, inactive_nM=100).validate()
    with pytest.raises(ValueError):
        QSARConfig(output_dir="", data_source="chembl", target_chembl_id="CHEMBL1").validate()


def test_end_to_end_train_and_predict(tmp_path):
    from qsar_gui.backend.pipeline import train_full
    from qsar_gui.backend.predictor import predict_from_smiles
    data_file = tmp_path / "data.csv"
    df = synthetic(160)
    df.to_csv(data_file, index=False)
    active_nM = float(df.IC50.quantile(0.40))       # the most potent 40% are active
    inactive_nM = float(df.IC50.quantile(0.60))     # the least potent 40% are inactive
    out = tmp_path / "out"
    cfg = QSARConfig(output_dir=str(out), data_source="file", input_file=str(data_file),
                     task="both", active_nM=active_nM, inactive_nM=inactive_nM, desc_3d=[],
                     fp_types=["ECFP4"], fp_nbits=256, feature_sets=["1D", "2D", "FP", "PH", "1D+2D+FP"],
                     ad_method="both",
                     enabled_models=["Ridge", "RandomForest", "XGBoost", "Stacking"],
                     n_scramble=2, n_folds=3)
    res = train_full(cfg, log_cb=lambda m: None)
    for f in ("best_model.pkl", "best_model_meta.json", "curated_data.csv", "results_regression.csv",
              "results_classification.csv", "run_log.txt", "test_set_predictions.csv",
              "applicability_domain.csv", "y_randomization.csv", "features/1D_descriptors.csv",
              "features/PH_pharmacophore.csv"):
        assert (out / f).exists(), f
    figs = os.listdir(out / "figures")
    assert "01_activity_distribution.png" in figs and "03_observed_vs_predicted.png" in figs
    assert "10_classification_roc_pr.png" in figs and "05_y_randomization.png" in figs
    assert "06b_williams_plot.png" in figs
    dom = pd.read_csv(out / "applicability_domain.csv")
    assert set(dom.domain) <= {"IN", "OUT"} and set(dom.set) == {"training", "test"}
    assert res["meta"]["regression"]["test"]["r2"] > 0.3
    pred = predict_from_smiles(str(out / "best_model.pkl"), ["Cc1ccccc1", "bad_smiles", "CCc1ccncc1"])
    assert pred.valid.tolist() == [True, False, True]
    assert np.isfinite(pred.pred_pIC50[0]) and np.isnan(pred.pred_pIC50[1])
    assert pred.class_from_value[0] in ("active", "inactive", "intermediate")
    assert pred.domain[0] in ("IN", "OUT") and pred.domain[1] is None
    assert 0.0 <= pred.prob_active[0] <= 1.0
