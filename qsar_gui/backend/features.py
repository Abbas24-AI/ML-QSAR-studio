"""Molecular features in five categories.

    1D  constitutional counts and functional-group counts
    2D  RDKit physicochemical / topological descriptors and 2D autocorrelations
    3D  shape, 3D autocorrelation, RDF, MoRSE, WHIM, GETAWAY, USR, USRCAT
    FP  structural fingerprints (ECFP, FCFP, MACCS, RDKit, atom pair, torsion, ...)
    PH  pharmacophore features (ErG, 2D pharmacophore fingerprint, feature counts)

Every feature is computed per molecule with nothing fitted on the dataset, so
the same code gives identical columns at training and at prediction time.
Missing values, constant columns and scaling are handled later inside the
model pipeline (fitted on the training data only).
"""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import (AllChem, ChemicalFeatures, Descriptors, Descriptors3D, MACCSkeys,
                        rdFingerprintGenerator, rdMolDescriptors)

RDLogger.DisableLog("rdApp.*")

BLOCKS = ["1D", "2D", "3D", "FP", "PH"]
BLOCK_LABELS = {"1D": "1D descriptors", "2D": "2D descriptors", "3D": "3D descriptors",
                "FP": "Fingerprints", "PH": "Pharmacophore"}

# ---- options inside each category (key -> label) ---------------------------
OPTIONS_1D = {
    "constitutional": "Constitutional: atom, bond, ring and H-bond counts, weights (46)",
    "fragments": "Functional-group counts: RDKit fr_ descriptors (85)",
}
OPTIONS_2D = {
    "rdkit2d": "RDKit 2D: logP, MR, TPSA, QED, connectivity, kappa, EState, VSA, BCUT (~100)",
    "autocorr2d": "2D autocorrelation: Moreau-Broto, Moran, Geary (192)",
}
OPTIONS_3D = {
    "shape": "Shape: PMI, NPR, asphericity, eccentricity, radius of gyration, PBF (11)",
    "autocorr3d": "3D autocorrelation (80)",
    "rdf": "RDF: radial distribution function (210)",
    "morse": "3D-MoRSE (224)",
    "whim": "WHIM (114)",
    "getaway": "GETAWAY (273)",
    "usr": "USR shape moments (12)",
    "usrcat": "USRCAT: shape + pharmacophore atom types (60)",
}
OPTIONS_FP = {
    "ECFP4": "ECFP4: Morgan radius 2", "ECFP6": "ECFP6: Morgan radius 3",
    "FCFP4": "FCFP4: feature Morgan radius 2", "FCFP6": "FCFP6: feature Morgan radius 3",
    "MACCS": "MACCS keys (167)", "RDKIT": "RDKit path fingerprint",
    "AtomPair": "Atom pair", "Torsion": "Topological torsion", "Avalon": "Avalon",
    "EState": "EState atom-type counts (79)", "Pattern": "Pattern (substructure)",
    "Layered": "Layered",
}
OPTIONS_PH = {
    "erg": "ErG: extended reduced graph pharmacophore descriptor (315)",
    "pharm2d": "2D pharmacophore fingerprint: 2- and 3-point, topological distances",
    "counts": "Pharmacophore feature counts: donor, acceptor, aromatic, hydrophobe, charged (8)",
}
OPTIONS = {"1D": OPTIONS_1D, "2D": OPTIONS_2D, "3D": OPTIONS_3D, "FP": OPTIONS_FP, "PH": OPTIONS_PH}
DEFAULTS = {
    "1D": ["constitutional", "fragments"],
    "2D": ["rdkit2d", "autocorr2d"],
    "3D": ["shape", "autocorr3d", "rdf", "morse", "whim", "usrcat"],
    "FP": ["ECFP4", "ECFP6", "FCFP4", "FCFP6", "MACCS", "RDKIT", "AtomPair", "Torsion"],
    "PH": ["erg", "pharm2d", "counts"],
}

# ---- 1D --------------------------------------------------------------------
_ELEMENTS = [("nC", 6), ("nN", 7), ("nO", 8), ("nS", 16), ("nP", 15), ("nF", 9), ("nCl", 17),
             ("nBr", 35), ("nI", 53)]
_DESC = dict(Descriptors.descList)
_CONST_RDKIT = ["MolWt", "HeavyAtomMolWt", "ExactMolWt", "NumValenceElectrons",
                "NumRadicalElectrons", "HeavyAtomCount", "NumHeteroatoms", "RingCount",
                "NumAromaticRings", "NumAliphaticRings", "NumSaturatedRings",
                "NumAromaticHeterocycles", "NumAromaticCarbocycles", "NumAliphaticHeterocycles",
                "NumAliphaticCarbocycles", "NumSaturatedHeterocycles", "NumSaturatedCarbocycles",
                "NumHDonors", "NumHAcceptors", "NHOHCount", "NOCount", "NumRotatableBonds",
                "FractionCSP3"]
_CONST_RDKIT = [n for n in _CONST_RDKIT if n in _DESC]
NAMES_CONST = (_CONST_RDKIT + [n for n, _ in _ELEMENTS]
               + ["nHalogen", "nH", "nAtoms", "nBonds", "nSingleBonds", "nDoubleBonds",
                  "nTripleBonds", "nAromaticBonds", "nAromaticAtoms", "FormalCharge",
                  "nStereoCenters", "nSpiroAtoms", "nBridgeheadAtoms", "nAmideBonds"])
NAMES_FRAG = [n for n, _ in Descriptors.descList if n.startswith("fr_")]
_SKIP_2D = set(_CONST_RDKIT) | set(NAMES_FRAG)
NAMES_RDKIT2D = [n for n, _ in Descriptors.descList if n not in _SKIP_2D]
NAMES_AUTOCORR2D = [f"AUTOCORR2D_{i + 1}" for i in range(192)]

NAMES_SHAPE = ["Asphericity", "Eccentricity", "InertialShapeFactor", "NPR1", "NPR2",
               "PMI1", "PMI2", "PMI3", "RadiusOfGyration", "SpherocityIndex", "PBF"]
_VEC3D = {  # key -> (function, length, prefix)
    "autocorr3d": (rdMolDescriptors.CalcAUTOCORR3D, 80, "AUTOCORR3D"),
    "rdf": (rdMolDescriptors.CalcRDF, 210, "RDF"),
    "morse": (rdMolDescriptors.CalcMORSE, 224, "MORSE"),
    "whim": (rdMolDescriptors.CalcWHIM, 114, "WHIM"),
    "getaway": (rdMolDescriptors.CalcGETAWAY, 273, "GETAWAY"),
    "usr": (rdMolDescriptors.GetUSR, 12, "USR"),
    "usrcat": (rdMolDescriptors.GetUSRCAT, 60, "USRCAT"),
}

_FDEF = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
_FEAT_FACTORY = None
_SIG_FACTORY = None
PH_FAMILIES = ["Donor", "Acceptor", "NegIonizable", "PosIonizable", "ZnBinder", "Aromatic",
               "Hydrophobe", "LumpedHydrophobe"]


def _feat_factory():
    global _FEAT_FACTORY
    if _FEAT_FACTORY is None:
        _FEAT_FACTORY = ChemicalFeatures.BuildFeatureFactory(_FDEF)
    return _FEAT_FACTORY


def _sig_factory():
    """2D pharmacophore signature: 2- and 3-point pharmacophores over six
    feature families with three topological-distance bins."""
    global _SIG_FACTORY
    if _SIG_FACTORY is None:
        from rdkit.Chem.Pharm2D.SigFactory import SigFactory
        sf = SigFactory(_feat_factory(), minPointCount=2, maxPointCount=3,
                        trianglePruneBins=False)
        sf.SetBins([(0, 2), (2, 5), (5, 8)])
        sf.skipFeats = ["ZnBinder", "LumpedHydrophobe"]
        sf.Init()
        _SIG_FACTORY = sf
    return _SIG_FACTORY


def _safe(v: Any) -> float:
    try:
        v = float(v)
    except Exception:  # noqa: BLE001
        return np.nan
    return v if np.isfinite(v) and abs(v) < 1e10 else np.nan


def _by_names(mols: List[Any], names: List[str]) -> np.ndarray:
    X = np.full((len(mols), len(names)), np.nan)
    funcs = [_DESC[n] for n in names]
    for i, mol in enumerate(mols):
        if mol is None:
            continue
        for j, fn in enumerate(funcs):
            try:
                X[i, j] = _safe(fn(mol))
            except Exception:  # noqa: BLE001
                pass
    return X


def _constitutional(mols: List[Any]) -> np.ndarray:
    base = _by_names(mols, _CONST_RDKIT)
    extra = np.full((len(mols), len(NAMES_CONST) - len(_CONST_RDKIT)), np.nan)
    amide = Chem.MolFromSmarts("C(=O)[NX3]")
    for i, mol in enumerate(mols):
        if mol is None:
            continue
        try:
            z = [a.GetAtomicNum() for a in mol.GetAtoms()]
            el = [float(z.count(num)) for _, num in _ELEMENTS]
            mh = Chem.AddHs(mol)
            bt = [b.GetBondType() for b in mol.GetBonds()]
            row = el + [
                float(sum(z.count(k) for k in (9, 17, 35, 53))),
                float(mh.GetNumAtoms() - mol.GetNumAtoms()),
                float(mh.GetNumAtoms()), float(mh.GetNumBonds()),
                float(sum(1 for b in bt if b == Chem.BondType.SINGLE)),
                float(sum(1 for b in bt if b == Chem.BondType.DOUBLE)),
                float(sum(1 for b in bt if b == Chem.BondType.TRIPLE)),
                float(sum(1 for b in bt if b == Chem.BondType.AROMATIC)),
                float(sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())),
                float(Chem.GetFormalCharge(mol)),
                float(rdMolDescriptors.CalcNumAtomStereoCenters(mol)),
                float(rdMolDescriptors.CalcNumSpiroAtoms(mol)),
                float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol)),
                float(len(mol.GetSubstructMatches(amide))),
            ]
            extra[i] = row
        except Exception:  # noqa: BLE001
            pass
    return np.concatenate([base, extra], axis=1)


def calc_1d(mols: List[Any], groups: List[str]) -> Tuple[np.ndarray, List[str]]:
    parts, names = [], []
    if "constitutional" in groups:
        parts.append(_constitutional(mols)); names += NAMES_CONST
    if "fragments" in groups:
        parts.append(_by_names(mols, NAMES_FRAG)); names += NAMES_FRAG
    return _cat(parts, len(mols)), names


def calc_2d(mols: List[Any], groups: List[str]) -> Tuple[np.ndarray, List[str]]:
    parts, names = [], []
    if "rdkit2d" in groups:
        parts.append(_by_names(mols, NAMES_RDKIT2D)); names += NAMES_RDKIT2D
    if "autocorr2d" in groups:
        X = np.full((len(mols), 192), np.nan)
        for i, mol in enumerate(mols):
            if mol is None:
                continue
            try:
                X[i] = [_safe(v) for v in rdMolDescriptors.CalcAUTOCORR2D(mol)]
            except Exception:  # noqa: BLE001
                pass
        parts.append(X); names += NAMES_AUTOCORR2D
    return _cat(parts, len(mols)), names


def embed(mol: Any, seed: int = 42) -> Optional[Any]:
    """One 3D conformer (ETKDGv3 + MMFF94), or None if embedding fails."""
    try:
        m3 = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        if AllChem.EmbedMolecule(m3, params) != 0:
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(m3, params) != 0:
                return None
        try:
            AllChem.MMFFOptimizeMolecule(m3, maxIters=200)
        except Exception:  # noqa: BLE001
            pass
        return m3
    except Exception:  # noqa: BLE001
        return None


def names_3d(groups: List[str]) -> List[str]:
    names: List[str] = []
    if "shape" in groups:
        names += NAMES_SHAPE
    for key, (_fn, n, prefix) in _VEC3D.items():
        if key in groups:
            names += [f"{prefix}_{k + 1}" for k in range(n)]
    return names


def calc_3d(mols: List[Any], groups: List[str], seed: int = 42,
            log: Optional[Callable[[str], None]] = None,
            cancelled: Optional[Callable[[], bool]] = None) -> Tuple[np.ndarray, List[str]]:
    names = names_3d(groups)
    X = np.full((len(mols), len(names)), np.nan)
    shape_fns = [getattr(Descriptors3D, n) for n in NAMES_SHAPE[:-1]]
    for i, mol in enumerate(mols):
        if cancelled and cancelled():
            raise RuntimeError("Cancelled.")
        if log and i and i % 100 == 0:
            log(f"  3D conformers and descriptors: {i} / {len(mols)}")
        if mol is None:
            continue
        m3 = embed(mol, seed)
        if m3 is None:
            continue
        row: List[float] = []
        if "shape" in groups:
            for fn in shape_fns:
                try:
                    row.append(_safe(fn(m3)))
                except Exception:  # noqa: BLE001
                    row.append(np.nan)
            try:
                row.append(_safe(rdMolDescriptors.CalcPBF(m3)))
            except Exception:  # noqa: BLE001
                row.append(np.nan)
        for key, (fn, n, _prefix) in _VEC3D.items():
            if key not in groups:
                continue
            try:
                v = [_safe(x) for x in fn(m3)]
                row += v if len(v) == n else [np.nan] * n
            except Exception:  # noqa: BLE001
                row += [np.nan] * n
        X[i] = row
    return X, names


def _bitvect(fp: Any, n: int) -> np.ndarray:
    arr = np.zeros((n,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def _fp_fn(fp_type: str, nbits: int):
    """Return (function mol -> 1D array, length) for a fingerprint type."""
    G = rdFingerprintGenerator
    if fp_type in ("ECFP4", "ECFP6", "FCFP4", "FCFP6"):
        kw = {"radius": 2 if fp_type.endswith("4") else 3, "fpSize": nbits}
        if fp_type.startswith("F"):
            kw["atomInvariantsGenerator"] = G.GetMorganFeatureAtomInvGen()
        gen = G.GetMorganGenerator(**kw)
        return gen.GetFingerprintAsNumPy, nbits
    if fp_type == "RDKIT":
        return G.GetRDKitFPGenerator(fpSize=nbits).GetFingerprintAsNumPy, nbits
    if fp_type == "AtomPair":
        return G.GetAtomPairGenerator(fpSize=nbits).GetFingerprintAsNumPy, nbits
    if fp_type == "Torsion":
        return G.GetTopologicalTorsionGenerator(fpSize=nbits).GetFingerprintAsNumPy, nbits
    if fp_type == "MACCS":
        return (lambda m: _bitvect(MACCSkeys.GenMACCSKeys(m), 167)), 167
    if fp_type == "Avalon":
        from rdkit.Avalon import pyAvalonTools
        return (lambda m: _bitvect(pyAvalonTools.GetAvalonFP(m, nbits), nbits)), nbits
    if fp_type == "EState":
        from rdkit.Chem.EState import Fingerprinter
        return (lambda m: np.asarray(Fingerprinter.FingerprintMol(m)[0], dtype=float)), 79
    if fp_type == "Pattern":
        return (lambda m: _bitvect(Chem.PatternFingerprint(m, fpSize=nbits), nbits)), nbits
    if fp_type == "Layered":
        return (lambda m: _bitvect(Chem.LayeredFingerprint(m, fpSize=nbits), nbits)), nbits
    return None, 0


def calc_fp(mols: List[Any], fp_types: List[str], nbits: int) -> Tuple[np.ndarray, List[str]]:
    parts, names = [], []
    for fp_type in fp_types:
        try:
            fn, n = _fp_fn(fp_type, nbits)
        except Exception:  # noqa: BLE001
            fn, n = None, 0                  # e.g. Avalon not included in this RDKit build
        if fn is None:
            continue
        arr = np.zeros((len(mols), n), dtype=np.float32)
        for i, mol in enumerate(mols):
            if mol is None:
                continue
            try:
                arr[i] = fn(mol)
            except Exception:  # noqa: BLE001
                pass
        parts.append(arr)
        names += [f"{fp_type}_{k}" for k in range(n)]
    return _cat(parts, len(mols), np.float32), names


def calc_ph(mols: List[Any], groups: List[str]) -> Tuple[np.ndarray, List[str]]:
    parts, names = [], []
    if "erg" in groups:
        from rdkit.Chem import rdReducedGraphs
        X = np.full((len(mols), 315), np.nan)
        for i, mol in enumerate(mols):
            if mol is None:
                continue
            try:
                X[i] = rdReducedGraphs.GetErGFingerprint(mol)
            except Exception:  # noqa: BLE001
                pass
        parts.append(X); names += [f"ErG_{k + 1}" for k in range(315)]
    if "pharm2d" in groups:
        from rdkit.Chem.Pharm2D import Generate
        sf = _sig_factory()
        n = sf.GetSigSize()
        X = np.zeros((len(mols), n), dtype=float)
        for i, mol in enumerate(mols):
            if mol is None:
                continue
            try:
                fp = Generate.Gen2DFingerprint(mol, sf)
                on = list(fp.GetOnBits())
                if on:
                    X[i, on] = 1.0
            except Exception:  # noqa: BLE001
                pass
        parts.append(X); names += [f"Pharm2D_{k}" for k in range(n)]
    if "counts" in groups:
        ff = _feat_factory()
        X = np.full((len(mols), len(PH_FAMILIES)), np.nan)
        for i, mol in enumerate(mols):
            if mol is None:
                continue
            try:
                fams = [f.GetFamily() for f in ff.GetFeaturesForMol(mol)]
                X[i] = [float(fams.count(f)) for f in PH_FAMILIES]
            except Exception:  # noqa: BLE001
                pass
        parts.append(X); names += [f"PH_n{f}" for f in PH_FAMILIES]
    return _cat(parts, len(mols)), names


def _cat(parts: List[np.ndarray], n: int, dtype=float) -> np.ndarray:
    if not parts:
        return np.zeros((n, 0), dtype=dtype)
    return np.concatenate(parts, axis=1)


# ---- recipe / blocks / feature sets -----------------------------------------
def make_recipe(desc_1d: List[str], desc_2d: List[str], desc_3d: List[str],
                fp_types: List[str], pharm: List[str], fp_nbits: int, seed: int) -> Dict[str, Any]:
    return {"1D": [k for k in OPTIONS_1D if k in desc_1d],
            "2D": [k for k in OPTIONS_2D if k in desc_2d],
            "3D": [k for k in OPTIONS_3D if k in desc_3d],
            "FP": [k for k in OPTIONS_FP if k in fp_types],
            "PH": [k for k in OPTIONS_PH if k in pharm],
            "fp_nbits": int(fp_nbits), "seed": int(seed)}


def enabled_blocks(recipe: Dict[str, Any]) -> List[str]:
    return [b for b in BLOCKS if recipe.get(b)]


def build_blocks(mols: List[Any], recipe: Dict[str, Any], need: Optional[List[str]] = None,
                 log: Optional[Callable[[str], None]] = None,
                 cancelled: Optional[Callable[[], bool]] = None
                 ) -> Dict[str, Tuple[np.ndarray, List[str]]]:
    """Compute the feature blocks named in `need` (default: all enabled in the recipe)."""
    say = log or (lambda _m: None)
    want = [b for b in enabled_blocks(recipe) if need is None or b in need]
    blocks: Dict[str, Tuple[np.ndarray, List[str]]] = {}
    for b in want:
        if cancelled and cancelled():
            raise RuntimeError("Cancelled.")
        opts = recipe[b]
        say(f"  {BLOCK_LABELS[b]}: {', '.join(opts)} ...")
        if b == "1D":
            blocks[b] = calc_1d(mols, opts)
        elif b == "2D":
            blocks[b] = calc_2d(mols, opts)
        elif b == "3D":
            blocks[b] = calc_3d(mols, opts, seed=int(recipe.get("seed", 42)), log=log,
                                cancelled=cancelled)
        elif b == "FP":
            blocks[b] = calc_fp(mols, opts, int(recipe.get("fp_nbits", 1024)))
        elif b == "PH":
            blocks[b] = calc_ph(mols, opts)
        if blocks[b][0].shape[1] == 0:
            del blocks[b]
    return blocks


def candidate_feature_sets(available: List[str]) -> List[str]:
    """All feature sets offered for the enabled categories: each category alone,
    the descriptor combinations, descriptors + fingerprints, fingerprints +
    pharmacophore, and everything combined."""
    av = [b for b in BLOCKS if b in available]
    out: List[str] = list(av)
    desc = [b for b in ("1D", "2D", "3D") if b in av]

    def add(parts: List[str]) -> None:
        parts = [b for b in BLOCKS if b in parts]
        name = "+".join(parts)
        if len(parts) > 1 and name not in out:
            out.append(name)

    if "1D" in av and "2D" in av:
        add(["1D", "2D"])
    if "2D" in av and "3D" in av:
        add(["2D", "3D"])
    add(desc)                                            # all descriptors
    if "FP" in av:
        for d in desc:
            add([d, "FP"])
        if "1D" in av and "2D" in av:
            add(["1D", "2D", "FP"])
        add(desc + ["FP"])                               # descriptors + fingerprints
    if "PH" in av:
        if "FP" in av:
            add(["FP", "PH"])
        if "2D" in av:
            add(["2D", "PH"])
        add(desc + ["PH"])
    add(av)                                              # everything
    return out


def default_feature_sets(available: List[str]) -> List[str]:
    """A balanced default: every category alone, all descriptors, descriptors +
    fingerprints, fingerprints + pharmacophore, and everything."""
    av = [b for b in BLOCKS if b in available]
    cand = candidate_feature_sets(av)
    desc = [b for b in ("1D", "2D", "3D") if b in av]
    keep = set(av)
    for parts in (desc, [b for b in ("1D", "2D") if b in av] + (["FP"] if "FP" in av else []),
                  desc + (["FP"] if "FP" in av else []),
                  [b for b in ("FP", "PH") if b in av], av):
        keep.add("+".join(b for b in BLOCKS if b in parts))
    return [fs for fs in cand if fs in keep]


def feature_set_label(fs: str) -> str:
    parts = fs.split("+")
    if len(parts) == 1:
        return f"{fs}  ({BLOCK_LABELS[fs]})"
    desc = [p for p in parts if p in ("1D", "2D", "3D")]
    rest = [BLOCK_LABELS[p].lower() for p in parts if p not in ("1D", "2D", "3D")]
    bits = ([f"{'/'.join(desc)} descriptors"] if desc else []) + rest
    return f"{fs}  ({' + '.join(bits)})"


def assemble(blocks: Dict[str, Tuple[np.ndarray, List[str]]], feature_set: str
             ) -> Tuple[np.ndarray, List[str]]:
    parts = feature_set.split("+")
    X = np.concatenate([np.asarray(blocks[p][0], dtype=float) for p in parts], axis=1)
    names: List[str] = []
    for p in parts:
        names.extend(blocks[p][1])
    return X, names
