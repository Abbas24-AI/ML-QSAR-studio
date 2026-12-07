"""Data acquisition and curation.

Two sources are supported:
  * ChEMBL  - bioactivity records for a target, fetched from the public REST API;
  * a file  - the user's own table (CSV / TSV / TXT / XLSX) with a SMILES column
              and either an activity value, a p-value (pIC50 ...) or an
              active / inactive label.

Curation: parse with RDKit, keep the largest fragment (salt stripping), write a
canonical SMILES, merge replicate measurements of the same compound (median),
and assign activity classes from the user's active / inactive thresholds.
"""
from __future__ import annotations

import json
import math
import os
import time
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from .config import UNIT_FACTORS_TO_NM

RDLogger.DisableLog("rdApp.*")

CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
P_MIN, P_MAX = 2.0, 12.0

SMILES_COLS = ["smiles", "canonical_smiles", "smile", "structure"]
ID_COLS = ["chembl_id", "molecule_chembl_id", "compound_id", "id", "name", "compound"]
P_COLS = ["pactivity", "pic50", "pki", "pec50", "pkd", "pchembl_value", "pchembl"]
VALUE_COLS = ["standard_value", "ic50", "ki", "ec50", "kd", "activity", "value",
              "activity_value", "ic50_nm", "ki_nm", "ec50_nm"]
LABEL_COLS = ["label", "class", "activity_class", "active", "outcome", "activity_label"]
ACTIVE_WORDS = {"active", "1", "1.0", "true", "yes", "a", "act", "positive"}
INACTIVE_WORDS = {"inactive", "0", "0.0", "false", "no", "i", "inact", "negative"}


def nm_to_p(value_nm: float) -> float:
    """Convert an activity in nM to its negative log10 molar value (pIC50 ...)."""
    return 9.0 - math.log10(value_nm)


def p_to_nm(p: float) -> float:
    return 10.0 ** (9.0 - p)


# --------------------------------------------------------------------------- #
# ChEMBL
# --------------------------------------------------------------------------- #
def parse_chembl_activities(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Turn ChEMBL activity records into rows of (compound_id, smiles, value_nM)."""
    rows = []
    for r in records:
        smi = r.get("canonical_smiles")
        val = r.get("standard_value")
        units = (r.get("standard_units") or "").strip()
        rel = (r.get("standard_relation") or r.get("relation") or "=").strip()
        if not smi or val in (None, ""):
            continue
        if rel not in ("=", "'='"):
            continue                      # censored values (>, <) are not usable for regression
        if r.get("data_validity_comment"):
            continue                      # ChEMBL flagged the value as suspect
        factor = UNIT_FACTORS_TO_NM.get(units.replace("µ", "u").replace("μ", "u"))
        if factor is None:
            continue
        try:
            v = float(val) * factor
        except (TypeError, ValueError):
            continue
        if v <= 0:
            continue
        rows.append({"compound_id": r.get("molecule_chembl_id", ""), "smiles": smi,
                     "value_nM": v})
    return pd.DataFrame(rows, columns=["compound_id", "smiles", "value_nM"])


def fetch_chembl(target_chembl_id: str, standard_type: str = "IC50",
                 log: Optional[Callable[[str], None]] = None,
                 cancelled: Optional[Callable[[], bool]] = None,
                 page_size: int = 1000, timeout: int = 60) -> pd.DataFrame:
    """Download all activity records of one type for a ChEMBL target."""
    target = target_chembl_id.strip().upper()
    params = {
        "target_chembl_id": target,
        "standard_type": standard_type,
        "standard_value__isnull": "false",
        "limit": page_size,
        "offset": 0,
    }
    records: List[Dict[str, Any]] = []
    total = None
    while True:
        if cancelled and cancelled():
            raise RuntimeError("Cancelled.")
        url = CHEMBL_API + "?" + urllib.parse.urlencode(params)
        last_exc: Optional[Exception] = None
        payload = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"Accept": "application/json",
                                                           "User-Agent": "ML-QSAR-Studio"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(2 * (attempt + 1))
        if payload is None:
            raise RuntimeError(
                f"Could not reach ChEMBL for {target} ({type(last_exc).__name__}: {last_exc}). "
                "Check the internet connection, or use 'My own data file' instead.")
        page = payload.get("activities", [])
        records.extend(page)
        meta = payload.get("page_meta", {}) or {}
        total = meta.get("total_count", total)
        if log:
            log(f"  ChEMBL: {len(records)} / {total if total is not None else '?'} records")
        if not meta.get("next") or not page:
            break
        params["offset"] += page_size
    if not records:
        raise RuntimeError(f"ChEMBL returned no {standard_type} records for {target}. "
                           "Check the target ID and the activity type.")
    df = parse_chembl_activities(records)
    if df.empty:
        raise RuntimeError(f"No usable {standard_type} values (exact, with concentration units) "
                           f"were found for {target}.")
    return df


# --------------------------------------------------------------------------- #
# User file
# --------------------------------------------------------------------------- #
def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def read_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext in (".tsv", ".tab"):
        return pd.read_csv(path, sep="\t")
    if ext in (".smi", ".txt"):
        df = pd.read_csv(path, sep=None, engine="python", header=None)
        first = str(df.iloc[0, 0]).strip().lower()
        if first in SMILES_COLS:
            df.columns = [str(c) for c in df.iloc[0]]
            return df.iloc[1:].reset_index(drop=True)
        names = ["smiles", "compound_id", "value"][: df.shape[1]]
        df.columns = names + [f"col{i}" for i in range(len(names), df.shape[1])]
        return df
    return pd.read_csv(path, sep=None, engine="python")


def load_user_file(path: str, units: str = "nM") -> Tuple[pd.DataFrame, str]:
    """Read the user's table. Returns (dataframe, kind) where kind describes what
    was found: 'value' (activity or p-value) or 'label' (active / inactive only).
    Output columns: compound_id, smiles, and value_nM and / or label."""
    df = read_table(path)
    if df.empty:
        raise RuntimeError("The input file is empty.")
    smi_col = _find_col(df, SMILES_COLS)
    if smi_col is None:
        raise RuntimeError("The input file needs a column named 'smiles'. Found columns: "
                           + ", ".join(map(str, df.columns)))
    id_col = _find_col(df, ID_COLS)
    p_col = _find_col(df, P_COLS)
    v_col = _find_col(df, VALUE_COLS)
    l_col = _find_col(df, LABEL_COLS)

    out = pd.DataFrame({"smiles": df[smi_col].astype(str).str.strip()})
    out["compound_id"] = (df[id_col].astype(str) if id_col is not None
                          else [f"CPD_{i + 1:05d}" for i in range(len(df))])
    kind = None
    if p_col is not None:
        p = pd.to_numeric(df[p_col], errors="coerce")
        out["value_nM"] = [p_to_nm(x) if pd.notna(x) else np.nan for x in p]
        kind = "value"
    elif v_col is not None:
        factor = UNIT_FACTORS_TO_NM.get(units, 1.0)
        v = pd.to_numeric(df[v_col], errors="coerce") * factor
        out["value_nM"] = v.where(v > 0)
        kind = "value"
    if l_col is not None:
        raw = df[l_col].astype(str).str.strip().str.lower()
        lab = pd.Series(np.nan, index=df.index, dtype=object)
        lab[raw.isin(ACTIVE_WORDS)] = "active"
        lab[raw.isin(INACTIVE_WORDS)] = "inactive"
        out["label"] = lab.values
        if kind is None:
            kind = "label"
    if kind is None:
        raise RuntimeError(
            "The input file needs, besides 'smiles', one of: an activity column "
            "(IC50 / Ki / EC50 / standard_value / value), a p-value column (pIC50 / pKi / "
            "pActivity) or a class column (label / class / active). Found columns: "
            + ", ".join(map(str, df.columns)))
    return out, kind


# --------------------------------------------------------------------------- #
# Curation
# --------------------------------------------------------------------------- #
def standardise_smiles(smi: str) -> Tuple[Optional[str], Optional[Any]]:
    """Parse, keep the largest fragment, return (canonical SMILES, mol)."""
    try:
        mol = Chem.MolFromSmiles(smi)
    except Exception:  # noqa: BLE001
        mol = None
    if mol is None or mol.GetNumHeavyAtoms() == 0:
        return None, None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    try:
        can = Chem.MolToSmiles(mol)
        mol = Chem.MolFromSmiles(can)
    except Exception:  # noqa: BLE001
        return None, None
    if mol is None or mol.GetNumHeavyAtoms() < 3:
        return None, None
    return can, mol


def assign_class(p: float, p_active: float, p_inactive: float) -> str:
    if p >= p_active:
        return "active"
    if p <= p_inactive:
        return "inactive"
    return "intermediate"


def curate(df: pd.DataFrame, active_nM: float, inactive_nM: float,
           log: Optional[Callable[[str], None]] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Standardise structures, merge replicates and assign activity classes.

    Returns the curated table (one row per unique compound) with columns
    compound_id, smiles, n_measurements, value_nM, pActivity, activity_class,
    plus a summary dictionary. Molecule objects are not stored in the table.
    """
    say = log or (lambda _m: None)
    n_in = len(df)
    can, keep = [], []
    for smi in df["smiles"].astype(str):
        c, _ = standardise_smiles(smi)
        can.append(c)
        keep.append(c is not None)
    df = df.assign(smiles=can)[keep].copy()
    n_valid = len(df)

    has_value = "value_nM" in df.columns and df["value_nM"].notna().any()
    has_label = "label" in df.columns and df["label"].notna().any()
    p_active, p_inactive = nm_to_p(active_nM), nm_to_p(inactive_nM)

    rows = []
    n_conflict = 0
    for smi, g in df.groupby("smiles", sort=False):
        row: Dict[str, Any] = {"compound_id": str(g["compound_id"].iloc[0]), "smiles": smi,
                               "n_measurements": int(len(g))}
        p = np.nan
        if has_value:
            vals = g["value_nM"].dropna()
            vals = vals[vals > 0]
            if len(vals):
                ps = 9.0 - np.log10(vals.values.astype(float))
                p = float(np.median(ps))
                row["n_measurements"] = int(len(vals))
                row["p_sd"] = float(np.std(ps)) if len(ps) > 1 else 0.0
        if not np.isnan(p) and not (P_MIN <= p <= P_MAX):
            continue
        row["pActivity"] = p
        row["value_nM"] = p_to_nm(p) if not np.isnan(p) else np.nan
        cls = None
        if has_label:
            labs = set(g["label"].dropna())
            if len(labs) == 1:
                cls = labs.pop()
            elif len(labs) > 1:
                n_conflict += 1
                cls = "conflict"
        if cls is None:
            cls = assign_class(p, p_active, p_inactive) if not np.isnan(p) else "unlabelled"
        row["activity_class"] = cls
        if np.isnan(p) and cls in ("unlabelled", "conflict"):
            continue
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("No usable compounds remained after curation.")
    counts = out["activity_class"].value_counts().to_dict()
    summary = {
        "n_input_rows": int(n_in),
        "n_valid_structures": int(n_valid),
        "n_unique_compounds": int(len(out)),
        "n_replicates_merged": int(n_valid - len(df["smiles"].unique())),
        "n_with_value": int(out["pActivity"].notna().sum()),
        "n_active": int(counts.get("active", 0)),
        "n_inactive": int(counts.get("inactive", 0)),
        "n_intermediate": int(counts.get("intermediate", 0)),
        "n_label_conflicts_removed": int(n_conflict),
        "active_threshold_nM": float(active_nM),
        "inactive_threshold_nM": float(inactive_nM),
        "active_threshold_p": float(p_active),
        "inactive_threshold_p": float(p_inactive),
        "has_values": bool(out["pActivity"].notna().any()),
    }
    say(f"  Input rows: {n_in}; valid structures: {n_valid}; unique compounds: {len(out)} "
        f"({summary['n_replicates_merged']} replicate rows merged by median)")
    say(f"  Classes: {summary['n_active']} active (<= {active_nM:g} nM), "
        f"{summary['n_inactive']} inactive (>= {inactive_nM:g} nM), "
        f"{summary['n_intermediate']} intermediate (not used for classification)")
    return out.reset_index(drop=True), summary


def mols_from_smiles(smiles: List[str]) -> List[Any]:
    return [Chem.MolFromSmiles(s) for s in smiles]
