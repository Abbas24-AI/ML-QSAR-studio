"""ML-QSAR Studio main window (PyQt6)."""
from __future__ import annotations

import math
import os
from typing import List, Optional

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QRadioButton, QScrollArea, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
    QTabWidget, QTextBrowser, QVBoxLayout, QWidget,
)

from .. import __affiliation__, __app_name__, __author__, __version__
from ..backend.config import ACTIVITY_TYPES, MODEL_CHOICES, QSARConfig
from .resources import asset, manual_path
from .theme import MUTED, SUNWAY_BLUE
from .worker import PredictThread, TrainThread

TAB_HOME, TAB_DATA, TAB_FEAT, TAB_MODEL, TAB_TRAIN, TAB_RESULT, TAB_PRED, TAB_HELP, TAB_ABOUT = range(9)


def _cell(val) -> str:
    """Text for a table cell: 3 decimals for numbers, blank for missing values."""
    if val is None:
        return ""
    if isinstance(val, bool) or getattr(getattr(val, "dtype", None), "kind", "") == "b":
        return str(bool(val))
    if isinstance(val, str):
        return "" if val == "nan" else val
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if f != f:
        return ""
    if f == int(f) and abs(f) < 1e9 and not isinstance(val, float) and "float" not in type(val).__name__:
        return str(int(f))
    return f"{f:.3f}" if abs(f) < 1e5 else f"{f:.3g}"


def _fit_columns(table, max_width: int = 240) -> None:
    """Size columns to their content but keep long SMILES from hiding the rest."""
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    table.resizeColumnsToContents()
    for j in range(table.columnCount()):
        if table.columnWidth(j) > max_width:
            table.setColumnWidth(j, max_width)


def _h(text: str, name: str = "h2") -> QLabel:
    lab = QLabel(text)
    lab.setObjectName(name)
    return lab


def _muted(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("muted")
    lab.setWordWrap(True)
    return lab


def _secondary(text: str) -> QPushButton:
    b = QPushButton(text)
    b.setObjectName("secondary")
    return b


def _logo(name: str, max_w: int, max_h: int, fallback: str) -> QLabel:
    lab = QLabel()
    lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
    path = asset(name)
    if os.path.exists(path):
        pm = QPixmap(path)
        lab.setPixmap(pm.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation))
    else:
        lab.setText(fallback)
        lab.setStyleSheet(f"font-weight:800;color:{SUNWAY_BLUE};")
    return lab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{__app_name__} {__version__} - Sunway University")
        self.resize(1180, 800)
        self._train: Optional[TrainThread] = None
        self._predict: Optional[PredictThread] = None
        self._figures: List[str] = []
        self._last_pred = None

        central = QWidget()
        central.setObjectName("page")
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 6)
        root.addWidget(self._header())
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        self.status = QLabel("")
        self.status.setObjectName("status")
        root.addWidget(self.status)
        self.setCentralWidget(central)

        self.tabs.addTab(self._home_tab(), "Home")
        self.tabs.addTab(self._data_tab(), "1  Data")
        self.tabs.addTab(self._features_tab(), "2  Features")
        self.tabs.addTab(self._models_tab(), "3  Models")
        self.tabs.addTab(self._train_tab(), "4  Train")
        self.tabs.addTab(self._results_tab(), "5  Results")
        self.tabs.addTab(self._predict_tab(), "6  Predict")
        self.tabs.addTab(self._help_tab(), "Manual")
        self.tabs.addTab(self._about_tab(), "About")
        self._update_thresholds()
        self._toggle_source()
        self._refresh_gpu()

    # ------------------------------------------------------------------ #
    def _header(self) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(4, 2, 4, 2)
        h.addWidget(_logo("sunway_university.png", 190, 70, "SUNWAY UNIVERSITY"))
        box = QVBoxLayout()
        box.setSpacing(0)
        box.addWidget(_h(__app_name__, "h1"))
        box.addWidget(_muted("Automated machine-learning QSAR: build, validate and apply "
                             "activity models for drug discovery"))
        h.addLayout(box, 1)
        self.gpu_label = QLabel("")
        self.gpu_label.setObjectName("status")
        self.gpu_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.gpu_label.setWordWrap(True)
        self.gpu_label.setMaximumWidth(330)
        h.addWidget(self.gpu_label)
        return w

    def _scroll(self, inner: QWidget) -> QScrollArea:
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QScrollArea.Shape.NoFrame)
        sc.setWidget(inner)
        return sc

    def _nav(self, back: Optional[int], nxt: Optional[int], next_text: str = "Next") -> QHBoxLayout:
        nav = QHBoxLayout()
        if back is not None:
            b = _secondary("Back")
            b.clicked.connect(lambda: self.tabs.setCurrentIndex(back))
            nav.addWidget(b)
        nav.addStretch(1)
        if nxt is not None:
            n = QPushButton(next_text)
            n.clicked.connect(lambda: self.tabs.setCurrentIndex(nxt))
            nav.addWidget(n)
        return nav

    # ------------------------------------------------------------------ Home
    def _home_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(30, 20, 30, 20)
        v.setSpacing(12)
        v.addWidget(_h(f"Welcome to {__app_name__}", "h1"))
        v.addWidget(_muted(
            "Build a validated QSAR model from a ChEMBL target ID or from your own data file, "
            "then predict the activity of new molecules. No programming is needed."))
        steps = QLabel(
            "<ol style='line-height:150%'>"
            "<li><b>Data</b> - choose a ChEMBL target or load your own file, and set the "
            "<b>active / inactive thresholds</b>.</li>"
            "<li><b>Features</b> - 1D, 2D and 3D descriptors, fingerprints, pharmacophore features "
            "and their combinations.</li>"
            "<li><b>Models</b> - algorithms, cross-validation, tuning, Y-randomization and the "
            "applicability-domain method.</li>"
            "<li><b>Train</b> - run the pipeline; progress and log are shown live.</li>"
            "<li><b>Results</b> - model table and saved figures.</li>"
            "<li><b>Predict</b> - apply the saved model to new SMILES; each prediction is flagged "
            "IN or OUT of the applicability domain.</li></ol>")
        steps.setWordWrap(True)
        steps.setStyleSheet("background:white;border:1px solid #d5dfe6;border-radius:8px;padding:10px;")
        v.addWidget(steps)
        start = QPushButton("Start - go to Data")
        start.setMinimumHeight(40)
        start.clicked.connect(lambda: self.tabs.setCurrentIndex(TAB_DATA))
        row = QHBoxLayout()
        row.addWidget(start)
        man = _secondary("Open the manual")
        man.setMinimumHeight(40)
        man.clicked.connect(lambda: self.tabs.setCurrentIndex(TAB_HELP))
        row.addWidget(man)
        row.addStretch(1)
        v.addLayout(row)
        v.addStretch(1)
        v.addWidget(_logo("sunway_fmls_sbmdc_banner.png", 900, 110,
                          "Sunway University - Faculty of Medical & Life Sciences - SBMDC"))
        foot = _muted(f"Developed by {__author__}, {__affiliation__}.")
        foot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(foot)
        return w

    # ------------------------------------------------------------------ Data
    def _data_tab(self) -> QWidget:
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(16, 12, 16, 12)

        src = QGroupBox("Data source")
        g = QGridLayout(src)
        self.rb_chembl = QRadioButton("ChEMBL target (needs internet)")
        self.rb_file = QRadioButton("My own data file")
        self.rb_chembl.setChecked(True)
        self.rb_chembl.toggled.connect(self._toggle_source)
        g.addWidget(self.rb_chembl, 0, 0)
        self.chembl_edit = QLineEdit("CHEMBL3629")
        self.chembl_edit.setPlaceholderText("e.g. CHEMBL203")
        g.addWidget(QLabel("ChEMBL target ID:"), 0, 1)
        g.addWidget(self.chembl_edit, 0, 2)
        g.addWidget(self.rb_file, 1, 0)
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText("CSV / TSV / XLSX with a 'smiles' column")
        self.btn_file = _secondary("Browse")
        self.btn_file.clicked.connect(self._pick_input)
        g.addWidget(QLabel("File:"), 1, 1)
        g.addWidget(self.file_edit, 1, 2)
        g.addWidget(self.btn_file, 1, 3)
        self.std_type = QComboBox()
        self.std_type.addItems(ACTIVITY_TYPES)
        self.std_units = QComboBox()
        self.std_units.addItems(["nM", "uM", "pM", "mM", "M"])
        g.addWidget(QLabel("Activity type:"), 2, 1)
        g.addWidget(self.std_type, 2, 2)
        g.addWidget(QLabel("Units of the value column (own file):"), 3, 1)
        g.addWidget(self.std_units, 3, 2)
        note = _muted("Own file: one row per measurement with a 'smiles' column and one of - "
                      "an activity column (IC50, Ki, EC50, standard_value or value), a p-value "
                      "column (pIC50, pKi, pActivity), or a class column (label / class / active "
                      "with active / inactive or 1 / 0). ChEMBL values are always converted to nM.")
        g.addWidget(note, 4, 0, 1, 4)
        g.setColumnStretch(2, 1)
        v.addWidget(src)

        thr = QGroupBox("Active / inactive definition (your input)")
        f = QFormLayout(thr)
        self.active_nM = QDoubleSpinBox()
        self.inactive_nM = QDoubleSpinBox()
        for sp, val in ((self.active_nM, 1000.0), (self.inactive_nM, 10000.0)):
            sp.setDecimals(3)
            sp.setRange(0.001, 1e9)
            sp.setValue(val)
            sp.setSuffix(" nM")
            sp.setMaximumWidth(220)
            sp.valueChanged.connect(self._update_thresholds)
        f.addRow("Active if activity value is at or below:", self.active_nM)
        f.addRow("Inactive if activity value is at or above:", self.inactive_nM)
        self.thr_info = _muted("")
        f.addRow(self.thr_info)
        self.task = QComboBox()
        self.task.addItem("Both: predict the value (regression) and the class (classification)", "both")
        self.task.addItem("Regression only: predict the activity value", "regression")
        self.task.addItem("Classification only: predict active / inactive", "classification")
        f.addRow("Task:", self.task)
        v.addWidget(thr)

        out = QGroupBox("Output")
        ho = QHBoxLayout(out)
        self.dir_edit = QLineEdit()
        self.dir_edit.setPlaceholderText("Folder where data, figures and the model are saved")
        bd = _secondary("Browse")
        bd.clicked.connect(self._pick_dir)
        ho.addWidget(QLabel("Output folder:"))
        ho.addWidget(self.dir_edit, 1)
        ho.addWidget(bd)
        v.addWidget(out)
        v.addStretch(1)
        v.addLayout(self._nav(TAB_HOME, TAB_FEAT, "Next: Features"))
        return self._scroll(inner)

    def _toggle_source(self) -> None:
        chembl = self.rb_chembl.isChecked()
        self.chembl_edit.setEnabled(chembl)
        self.file_edit.setEnabled(not chembl)
        self.btn_file.setEnabled(not chembl)
        self.std_units.setEnabled(not chembl)

    def _update_thresholds(self) -> None:
        a, i = self.active_nM.value(), self.inactive_nM.value()
        pa, pi = 9 - math.log10(a), 9 - math.log10(i)
        t = self.std_type.currentText() if hasattr(self, "std_type") else "IC50"
        if a > i:
            self.thr_info.setText("<span style='color:#c0392b'>The active threshold must not be "
                                  "larger than the inactive threshold.</span>")
            return
        mid = ("Compounds between the two values are 'intermediate' and are left out of the "
               "classification model." if a < i else
               "The two values are equal, so every compound is either active or inactive.")
        self.thr_info.setText(f"Active: p{t} >= {pa:.2f}.  Inactive: p{t} <= {pi:.2f}.  {mid} "
                              "Thresholds are always in nM (1 uM = 1000 nM).")

    def _pick_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select output folder")
        if d:
            self.dir_edit.setText(d)

    def _pick_input(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select data file", filter="Data files (*.csv *.tsv *.txt *.smi *.xlsx *.xls)")
        if path:
            self.file_edit.setText(path)
            self.rb_file.setChecked(True)

    # -------------------------------------------------------------- Features
    def _features_tab(self) -> QWidget:
        from ..backend import features as F
        self._F = F
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(16, 12, 16, 12)
        v.addWidget(_muted("Tick the feature categories to compute and the options inside each. "
                           "Then choose which feature sets (single categories and combinations) "
                           "the models are trained on."))
        grid = QGridLayout()
        self.cat_boxes = {}
        self.cat_lists = {}
        titles = {"1D": "1D descriptors (composition and functional groups)",
                  "2D": "2D descriptors (RDKit physicochemical and topological)",
                  "3D": "3D descriptors (one generated conformer; slowest)",
                  "FP": "Fingerprints", "PH": "Pharmacophore"}
        places = {"1D": (0, 0), "2D": (0, 1), "PH": (0, 2), "3D": (1, 0), "FP": (1, 1)}
        for key in F.BLOCKS:
            box = QGroupBox(titles[key])
            box.setCheckable(True)
            box.setChecked(True)
            bl = QVBoxLayout(box)
            lst = QListWidget()
            lst.setMinimumHeight(70 if key in ("1D", "2D", "PH") else 200)
            for opt, label in F.OPTIONS[key].items():
                it = QListWidgetItem(label)
                it.setData(Qt.ItemDataRole.UserRole, opt)
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(Qt.CheckState.Checked if opt in F.DEFAULTS[key]
                                 else Qt.CheckState.Unchecked)
                lst.addItem(it)
            bl.addWidget(lst)
            if key == "FP":
                hb = QHBoxLayout()
                hb.addWidget(QLabel("Bits per fingerprint:"))
                self.fp_nbits = QSpinBox()
                self.fp_nbits.setRange(256, 4096)
                self.fp_nbits.setSingleStep(256)
                self.fp_nbits.setValue(1024)
                hb.addWidget(self.fp_nbits)
                hb.addStretch(1)
                bl.addLayout(hb)
            box.toggled.connect(self._refresh_feature_sets)
            lst.itemChanged.connect(self._refresh_feature_sets)
            self.cat_boxes[key], self.cat_lists[key] = box, lst
            r, c = places[key]
            grid.addWidget(box, r, c)
        sets = QGroupBox("Feature sets to test (each is trained with every selected model)")
        sl = QVBoxLayout(sets)
        self.set_list = QListWidget()
        self.set_list.setMinimumHeight(200)
        sl.addWidget(self.set_list)
        row = QHBoxLayout()
        b_def, b_all, b_single = _secondary("Recommended"), _secondary("All"), _secondary("Singles only")
        b_def.clicked.connect(lambda: self._check_sets("default"))
        b_all.clicked.connect(lambda: self._check_sets("all"))
        b_single.clicked.connect(lambda: self._check_sets("single"))
        for bt in (b_def, b_all, b_single):
            row.addWidget(bt)
        row.addStretch(1)
        sl.addLayout(row)
        self.set_info = _muted("")
        sl.addWidget(self.set_info)
        grid.addWidget(sets, 1, 2)
        for c in range(3):
            grid.setColumnStretch(c, 1)
        v.addLayout(grid, 1)
        v.addLayout(self._nav(TAB_DATA, TAB_MODEL, "Next: Models"))
        self._refresh_feature_sets()
        return self._scroll(inner)

    def _selected_options(self, key: str) -> List[str]:
        if not self.cat_boxes[key].isChecked():
            return []
        lst = self.cat_lists[key]
        return [lst.item(i).data(Qt.ItemDataRole.UserRole) for i in range(lst.count())
                if lst.item(i).checkState() == Qt.CheckState.Checked]

    def _enabled_categories(self) -> List[str]:
        return [k for k in self._F.BLOCKS if self._selected_options(k)]

    def _refresh_feature_sets(self, *_args) -> None:
        if not hasattr(self, "set_list"):
            return
        F = self._F
        av = self._enabled_categories()
        previous = {self.set_list.item(i).data(Qt.ItemDataRole.UserRole):
                    self.set_list.item(i).checkState() for i in range(self.set_list.count())}
        default = set(F.default_feature_sets(av))
        self.set_list.blockSignals(True)
        self.set_list.clear()
        for fs in F.candidate_feature_sets(av):
            it = QListWidgetItem(F.feature_set_label(fs))
            it.setData(Qt.ItemDataRole.UserRole, fs)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            state = previous.get(fs, Qt.CheckState.Checked if fs in default else Qt.CheckState.Unchecked)
            it.setCheckState(state)
            self.set_list.addItem(it)
        self.set_list.blockSignals(False)
        try:
            self.set_list.itemChanged.disconnect()
        except TypeError:
            pass
        self.set_list.itemChanged.connect(lambda *_: self._update_set_info())
        self._update_set_info()

    def _check_sets(self, mode: str) -> None:
        F = self._F
        default = set(F.default_feature_sets(self._enabled_categories()))
        for i in range(self.set_list.count()):
            it = self.set_list.item(i)
            fs = it.data(Qt.ItemDataRole.UserRole)
            on = (mode == "all" or (mode == "default" and fs in default)
                  or (mode == "single" and "+" not in fs))
            it.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        self._update_set_info()

    def _selected_sets(self) -> List[str]:
        return [self.set_list.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(self.set_list.count())
                if self.set_list.item(i).checkState() == Qt.CheckState.Checked]

    def _update_set_info(self) -> None:
        n = len(self._selected_sets())
        self.set_info.setText(f"{n} feature set(s) selected. Run time grows with the number of "
                              "feature sets times the number of models.")

    # ---------------------------------------------------------------- Models
    def _models_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(16, 12, 16, 12)
        top = QHBoxLayout()
        mb = QGroupBox("Algorithms")
        ml = QVBoxLayout(mb)
        self.model_list = QListWidget()
        self.model_list.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        for name in MODEL_CHOICES:
            it = QListWidgetItem(name)
            self.model_list.addItem(it)
            it.setSelected(True)
        ml.addWidget(self.model_list)
        row = QHBoxLayout()
        ball, bfast = _secondary("Select all"), _secondary("Fast set")
        ball.clicked.connect(lambda: self._select_models(MODEL_CHOICES))
        bfast.clicked.connect(lambda: self._select_models(
            ["RandomForest", "XGBoost", "LightGBM", "SVM", "Ridge", "Stacking"]))
        row.addWidget(ball)
        row.addWidget(bfast)
        row.addStretch(1)
        ml.addLayout(row)
        ml.addWidget(_muted("For classification, ElasticNet and PLS are skipped and Ridge runs as "
                            "logistic regression. Stacking combines the three best models."))
        top.addWidget(mb, 1)

        tb = QGroupBox("Training settings")
        f = QFormLayout(tb)
        self.folds = QSpinBox(); self.folds.setRange(3, 10); self.folds.setValue(5)
        self.test_size = QDoubleSpinBox(); self.test_size.setRange(0.05, 0.5)
        self.test_size.setSingleStep(0.05); self.test_size.setValue(0.20)
        self.trials = QSpinBox(); self.trials.setRange(0, 500); self.trials.setValue(0)
        self.scramble = QSpinBox(); self.scramble.setRange(0, 500); self.scramble.setValue(20)
        self.ad_method = QComboBox()
        self.ad_method.addItem("Structural similarity (Tanimoto to training set)", "similarity")
        self.ad_method.addItem("Leverage (Williams plot, descriptor space)", "leverage")
        self.ad_method.addItem("Both (IN only if inside both)", "both")
        self.seed = QSpinBox(); self.seed.setRange(0, 999999); self.seed.setValue(42)
        self.use_gpu = QCheckBox("Use an NVIDIA GPU when available (XGBoost / LightGBM)")
        self.use_gpu.setChecked(True)
        f.addRow("Cross-validation folds:", self.folds)
        f.addRow("Test-set fraction (scaffold split):", self.test_size)
        f.addRow("Optuna trials for the top 3 models (0 = off):", self.trials)
        f.addRow("Y-randomization runs (0 = off):", self.scramble)
        f.addRow("Applicability domain (IN / OUT) by:", self.ad_method)
        f.addRow("Random seed:", self.seed)
        f.addRow(self.use_gpu)
        self.gpu_note = _muted("")
        f.addRow(self.gpu_note)
        top.addWidget(tb, 1)
        v.addLayout(top, 1)
        v.addLayout(self._nav(TAB_FEAT, TAB_TRAIN, "Next: Train"))
        return w

    def _select_models(self, names: List[str]) -> None:
        for i in range(self.model_list.count()):
            it = self.model_list.item(i)
            it.setSelected(it.text() in names)

    def _refresh_gpu(self) -> None:
        try:
            from ..backend.gpu import gpu_status_text
            text = gpu_status_text()
        except Exception as exc:  # noqa: BLE001
            text = f"GPU: unknown ({exc})"
        self.gpu_label.setText(text)
        self.gpu_note.setText(text + ". If a GPU run fails, the model is retried on the CPU "
                              "automatically.")

    # ----------------------------------------------------------------- Train
    def _train_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(16, 12, 16, 12)
        row = QHBoxLayout()
        self.btn_start = QPushButton("Start training")
        self.btn_start.setMinimumHeight(36)
        self.btn_start.clicked.connect(self._start_training)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setObjectName("danger")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_training)
        self.btn_open = _secondary("Open output folder")
        self.btn_open.clicked.connect(self._open_output)
        row.addWidget(self.btn_start)
        row.addWidget(self.btn_cancel)
        row.addStretch(1)
        row.addWidget(self.btn_open)
        v.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        v.addWidget(self.progress)
        self.progress_text = _muted("Ready.")
        v.addWidget(self.progress_text)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(20000)
        self.log.setStyleSheet("font-family: Menlo, Consolas, monospace; font-size: 12px;")
        v.addWidget(self.log, 1)
        v.addLayout(self._nav(TAB_MODEL, TAB_RESULT, "Go to Results"))
        return w

    def gather_config(self) -> QSARConfig:
        models = [i.text() for i in self.model_list.selectedItems()]
        sets = self._selected_sets()
        if not self._enabled_categories():
            raise ValueError("Tick at least one feature category with one option (Features tab).")
        if not sets:
            raise ValueError("Tick at least one feature set to test (Features tab).")
        cfg = QSARConfig(
            output_dir=self.dir_edit.text().strip(),
            data_source="chembl" if self.rb_chembl.isChecked() else "file",
            target_chembl_id=self.chembl_edit.text().strip(),
            input_file=self.file_edit.text().strip(),
            standard_type=self.std_type.currentText(),
            standard_units=self.std_units.currentText(),
            task=self.task.currentData(),
            active_nM=float(self.active_nM.value()),
            inactive_nM=float(self.inactive_nM.value()),
            test_size=float(self.test_size.value()),
            seed=int(self.seed.value()),
            desc_1d=self._selected_options("1D"), desc_2d=self._selected_options("2D"),
            desc_3d=self._selected_options("3D"), fp_types=self._selected_options("FP"),
            pharm=self._selected_options("PH"), fp_nbits=int(self.fp_nbits.value()),
            feature_sets=sets,
            enabled_models=[n for n in MODEL_CHOICES if n in models],
            n_trials=int(self.trials.value()), n_folds=int(self.folds.value()),
            n_scramble=int(self.scramble.value()), ad_method=self.ad_method.currentData(),
            use_gpu=self.use_gpu.isChecked(),
        )
        cfg.validate()
        if cfg.data_source == "file" and not os.path.exists(cfg.input_file):
            raise ValueError(f"Input file not found: {cfg.input_file}")
        return cfg

    def _start_training(self) -> None:
        try:
            cfg = self.gather_config()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Check the settings", str(exc))
            return
        self.log.clear()
        self.progress.setValue(0)
        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.status.setText("Training ...")
        t = TrainThread(cfg)
        t.log.connect(self.log.appendPlainText)
        t.progress.connect(self._on_progress)
        t.finished_ok.connect(self._train_finished)
        t.failed.connect(self._train_failed)
        self._train = t
        t.start()

    def _on_progress(self, pct: int, text: str) -> None:
        self.progress.setValue(pct)
        self.progress_text.setText(text)

    def _cancel_training(self) -> None:
        if self._train is not None:
            self._train.cancel()
            self.progress_text.setText("Cancelling after the current model ...")
            self.btn_cancel.setEnabled(False)

    def _train_finished(self, res: dict) -> None:
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.status.setText(f"Finished. Output: {res['output_dir']}")
        self.model_path.setText(os.path.join(res["output_dir"], "best_model.pkl"))
        self.load_results(res["output_dir"])
        self.tabs.setCurrentIndex(TAB_RESULT)

    def _train_failed(self, msg: str) -> None:
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.status.setText("Training stopped.")
        self.progress_text.setText("Stopped.")
        first = msg.splitlines()[0] if msg else "Unknown error"
        self.log.appendPlainText("\n" + msg)
        if first.startswith("Cancelled"):
            return
        QMessageBox.critical(self, "Training failed", first + "\n\nThe full error is in the log.")

    def _open_output(self) -> None:
        d = self.dir_edit.text().strip()
        if d and os.path.isdir(d):
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))

    # --------------------------------------------------------------- Results
    def _results_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(16, 12, 16, 12)
        row = QHBoxLayout()
        b = _secondary("Load results from a folder")
        b.clicked.connect(self._pick_results)
        row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        self.summary = QTextBrowser()
        self.summary.setMaximumHeight(215)
        self.summary.setHtml("<i>No results yet. Train a model or load a results folder.</i>")
        v.addWidget(self.summary)
        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(_h("Tables"))
        self.table_kind = QComboBox()
        self.table_kind.currentIndexChanged.connect(self._fill_table)
        lv.addWidget(self.table_kind)
        self.table = QTableWidget(0, 0)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        lv.addWidget(self.table)
        split.addWidget(left)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(_h("Figures (saved as 300 dpi PNG)"))
        self.fig_list = QComboBox()
        self.fig_list.currentIndexChanged.connect(self._show_figure)
        rv.addWidget(self.fig_list)
        self.fig_view = QLabel("")
        self.fig_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.fig_view.setMinimumSize(420, 320)
        self.fig_view.setStyleSheet("background:white;border:1px solid #d5dfe6;border-radius:6px;")
        rv.addWidget(self.fig_view, 1)
        split.addWidget(right)
        split.setSizes([520, 620])
        v.addWidget(split, 1)
        v.addLayout(self._nav(TAB_TRAIN, TAB_PRED, "Next: Predict"))
        self._tables = {}
        return w

    def _pick_results(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select a results folder")
        if d:
            self.load_results(d)

    def load_results(self, out_dir: str) -> None:
        import pandas as pd
        from ..backend.io_utils import load_json
        meta_path = os.path.join(out_dir, "best_model_meta.json")
        if not os.path.exists(meta_path):
            QMessageBox.warning(self, "No results", "best_model_meta.json was not found in this folder.")
            return
        meta = load_json(meta_path)
        pl = meta.get("p_label", "pActivity")
        thr = meta.get("thresholds", {})
        html = [f"<b>Thresholds:</b> active &le; {thr.get('active_nM', 0):g} nM, "
                f"inactive &ge; {thr.get('inactive_nM', 0):g} nM"]
        def num(v, fmt="{:.3f}"):
            return fmt.format(v) if isinstance(v, (int, float)) and v == v else "n/a"

        def verdict(ys):
            if not ys or not ys.get("n"):
                return "not run"
            ok = ys.get("passed")
            col = "#2e8b57" if ok else "#c0392b"
            return f"<b style='color:{col}'>{'PASSED' if ok else 'NOT PASSED'}</b>"

        r = meta.get("regression")
        if r:
            ys, ad = r.get("y_scrambling", {}), r.get("ad", {})
            html.append(
                f"<b>Regression ({pl}):</b> {r['model']} on {r['feature_set']} - "
                f"CV R&sup2; {r['cv_r2_mean']:.3f}; test R&sup2; {r['test']['r2']:.3f}, "
                f"RMSE {r['test']['rmse']:.3f}, MAE {r['test']['mae']:.3f} "
                f"(train {r['n_train']}, test {r['n_test']}; {r['split']} split); "
                f"90% prediction interval &plusmn;{r['conformal_q90']:.2f} "
                f"(test coverage {r['coverage_90pi']:.0%})<br>"
                f"<b>Y-randomization:</b> {verdict(ys)} - {ys.get('n', 0)} runs, randomized CV "
                f"R&sup2; mean {num(ys.get('scrambled_mean'))}, max {num(ys.get('scrambled_max'))}; "
                f"cR<sub>p</sub>&sup2; {num(ys.get('crp2'))}; p = {num(ys.get('p_value'))}<br>"
                f"<b>Applicability domain ({ad.get('method', '')}):</b> test set "
                f"<b>{ad.get('n_test_in', 0)} IN</b>, <b>{ad.get('n_test_out', 0)} OUT</b>; "
                f"RMSE in-domain {num(ad.get('test_rmse_in'))}, out-of-domain "
                f"{num(ad.get('test_rmse_out'))}")
        c = meta.get("classification")
        if c:
            t = c["test"]
            html.append(
                f"<b>Classification:</b> {c['model']} on {c['feature_set']} - "
                f"CV ROC-AUC {c['cv_auc_mean']:.3f}; test ROC-AUC {t['roc_auc']:.3f}, "
                f"PR-AUC {t['pr_auc']:.3f}, balanced accuracy {t['balanced_accuracy']:.3f}, "
                f"MCC {t['mcc']:.3f}, sensitivity {t['sensitivity']:.2f}, "
                f"specificity {t['specificity']:.2f}<br>"
                f"<b>Y-randomization:</b> {verdict(c.get('y_scrambling', {}))}; "
                f"<b>domain:</b> test set {c.get('ad', {}).get('n_test_in', 0)} IN, "
                f"{c.get('ad', {}).get('n_test_out', 0)} OUT")
        html.append(f"<span style='color:{MUTED}'>Folder: {out_dir}</span>")
        self.summary.setHtml("<br><br>".join(html))

        self._tables = {}
        self.table_kind.blockSignals(True)
        self.table_kind.clear()
        for label, fname in (("Regression models", "results_regression.csv"),
                             ("Classification models", "results_classification.csv"),
                             ("Applicability domain: IN / OUT per compound", "applicability_domain.csv"),
                             ("Y-randomization runs (regression)", "y_randomization.csv"),
                             ("Y-randomization runs (classification)", "y_randomization_classification.csv"),
                             ("Test-set predictions", "test_set_predictions.csv")):
            p = os.path.join(out_dir, fname)
            if os.path.exists(p):
                self._tables[label] = pd.read_csv(p)
                self.table_kind.addItem(label)
        self.table_kind.blockSignals(False)
        self._fill_table()

        fig_dir = os.path.join(out_dir, "figures")
        self._figures = sorted(os.path.join(fig_dir, f) for f in os.listdir(fig_dir)
                               if f.lower().endswith(".png")) if os.path.isdir(fig_dir) else []
        self.fig_list.blockSignals(True)
        self.fig_list.clear()
        self.fig_list.addItems([os.path.basename(f) for f in self._figures])
        self.fig_list.blockSignals(False)
        self._show_figure()
        self.dir_edit.setText(self.dir_edit.text() or out_dir)

    def _fill_table(self) -> None:
        df = self._tables.get(self.table_kind.currentText())
        if df is None:
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            return
        want = ["feature_set", "model", "cv_mean", "cv_std", "test_r2", "test_rmse", "test_mae",
                "test_roc_auc", "test_pr_auc", "test_balanced_accuracy", "test_mcc", "tuned",
                "device", "seconds", "error"]
        cols = [c for c in want if c in df.columns]
        if "model" not in df.columns:                     # domain / Y-randomization / predictions
            cols = list(df.columns)
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(df))
        for i in range(len(df)):
            for j, c in enumerate(cols):
                self.table.setItem(i, j, QTableWidgetItem(_cell(df.iloc[i][c])))
        _fit_columns(self.table)

    def _show_figure(self) -> None:
        i = self.fig_list.currentIndex()
        if i < 0 or i >= len(self._figures):
            self.fig_view.setText("No figure")
            return
        pm = QPixmap(self._figures[i])
        if pm.isNull():
            self.fig_view.setText("Could not load the figure")
            return
        size = self.fig_view.size()
        self.fig_view.setPixmap(pm.scaled(max(200, size.width() - 12), max(200, size.height() - 12),
                                          Qt.AspectRatioMode.KeepAspectRatio,
                                          Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        if self._figures:
            self._show_figure()

    # --------------------------------------------------------------- Predict
    def _predict_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(16, 12, 16, 12)
        row = QHBoxLayout()
        self.model_path = QLineEdit()
        self.model_path.setPlaceholderText("best_model.pkl from a training run")
        bm = _secondary("Select model")
        bm.clicked.connect(self._pick_model)
        row.addWidget(QLabel("Model:"))
        row.addWidget(self.model_path, 1)
        row.addWidget(bm)
        v.addLayout(row)
        self.smiles_text = QPlainTextEdit()
        self.smiles_text.setPlaceholderText("Paste SMILES here, one per line (optionally followed by "
                                            "a name), or load a file.")
        self.smiles_text.setMaximumHeight(170)
        v.addWidget(self.smiles_text)
        row2 = QHBoxLayout()
        bl = _secondary("Load SMILES file")
        bl.clicked.connect(self._pick_smiles_file)
        self.btn_predict = QPushButton("Predict")
        self.btn_predict.clicked.connect(self._run_predict)
        self.btn_save_pred = _secondary("Save predictions as CSV")
        self.btn_save_pred.setEnabled(False)
        self.btn_save_pred.clicked.connect(self._save_predictions)
        row2.addWidget(bl)
        row2.addStretch(1)
        row2.addWidget(self.btn_save_pred)
        row2.addWidget(self.btn_predict)
        v.addLayout(row2)
        self.pred_table = QTableWidget(0, 0)
        self.pred_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        v.addWidget(self.pred_table, 1)
        self.pred_info = _muted("domain = OUT means the molecule lies outside the applicability "
                                "domain of the model (unlike the training compounds), so its "
                                "prediction is less reliable.")
        v.addWidget(self.pred_info)
        v.addLayout(self._nav(TAB_RESULT, None))
        return w

    def _pick_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select best_model.pkl", filter="Model (*.pkl)")
        if path:
            self.model_path.setText(path)

    def _pick_smiles_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select SMILES file",
                                              filter="Text / CSV (*.txt *.smi *.csv *.tsv *.xlsx)")
        if not path:
            return
        try:
            from ..backend.data import read_table
            df = read_table(path)
            col = next((c for c in df.columns if str(c).strip().lower() in
                        ("smiles", "canonical_smiles")), df.columns[0])
            self.smiles_text.setPlainText("\n".join(df[col].astype(str).tolist()))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Could not read the file", str(exc))

    def _run_predict(self) -> None:
        model_path = self.model_path.text().strip()
        if not model_path or not os.path.exists(model_path):
            QMessageBox.critical(self, "Missing model", "Select a valid best_model.pkl.")
            return
        smiles, ids = [], []
        for line in self.smiles_text.toPlainText().splitlines():
            parts = line.replace(",", " ").split()
            if not parts or parts[0].lower() == "smiles":
                continue
            smiles.append(parts[0])
            ids.append(parts[1] if len(parts) > 1 else f"MOL_{len(smiles):04d}")
        if not smiles:
            QMessageBox.critical(self, "No input", "Paste or load at least one SMILES.")
            return
        self.btn_predict.setEnabled(False)
        self.status.setText(f"Predicting {len(smiles)} molecules ...")
        t = PredictThread(model_path, smiles, ids)
        t.finished_ok.connect(self._predict_done)
        t.failed.connect(self._predict_failed)
        self._predict = t
        t.start()

    def _predict_done(self, df) -> None:
        self.btn_predict.setEnabled(True)
        self._last_pred = df
        self.btn_save_pred.setEnabled(True)
        cols = [c for c in df.columns if c != "input_smiles"]
        self.pred_table.setColumnCount(len(cols))
        self.pred_table.setHorizontalHeaderLabels(cols)
        self.pred_table.setRowCount(len(df))
        for i in range(len(df)):
            for j, c in enumerate(cols):
                self.pred_table.setItem(i, j, QTableWidgetItem(_cell(df.iloc[i][c])))
        _fit_columns(self.pred_table)
        try:
            out = os.path.join(os.path.dirname(self.model_path.text().strip()), "predictions.csv")
            df.to_csv(out, index=False)
            self.status.setText(f"Predicted {len(df)} molecules. Saved: {out}")
        except Exception:  # noqa: BLE001
            self.status.setText(f"Predicted {len(df)} molecules.")

    def _predict_failed(self, msg: str) -> None:
        self.btn_predict.setEnabled(True)
        self.status.setText("Prediction failed.")
        QMessageBox.critical(self, "Prediction failed", msg)

    def _save_predictions(self) -> None:
        if self._last_pred is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save predictions", "predictions.csv", "CSV (*.csv)")
        if path:
            self._last_pred.to_csv(path, index=False)

    # ---------------------------------------------------------- Help / About
    def _help_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(16, 12, 16, 12)
        tb = QTextBrowser()
        tb.setOpenExternalLinks(True)
        path = manual_path()
        if path:
            with open(path, "r", encoding="utf-8") as fh:
                tb.setMarkdown(fh.read())
        else:
            tb.setPlainText("MANUAL.md was not found next to the application.")
        v.addWidget(tb)
        return w

    def _about_tab(self) -> QWidget:
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(30, 24, 30, 24)
        v.setSpacing(14)
        v.addWidget(_logo("sunway_university.png", 420, 190, "SUNWAY UNIVERSITY"))
        title = _h(f"{__app_name__}  v{__version__}", "h1")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(title)
        blurb = QLabel(
            "A desktop application that builds, validates and applies machine-learning QSAR "
            "models for drug discovery: ChEMBL or user data, user-defined active / inactive "
            "thresholds, 1D / 2D / 3D descriptors, fingerprints and pharmacophore features, "
            "regression and classification, scaffold-based validation, conformal prediction "
            "intervals, applicability domain (IN / OUT), Y-randomization and publication figures.")
        blurb.setWordWrap(True)
        blurb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        blurb.setMaximumWidth(860)
        row = QHBoxLayout()
        row.addStretch(1); row.addWidget(blurb); row.addStretch(1)
        v.addLayout(row)
        dev = QLabel(
            f"<div align='center'><b style='color:{SUNWAY_BLUE};font-size:15px'>Developer</b><br>"
            f"<b>{__author__}</b><br>"
            "Sunway Biofunctional Molecules Discovery Centre (SBMDC)<br>"
            "Faculty of Medical &amp; Life Sciences<br>"
            "Sunway University, 5 Jalan Universiti, Bandar Sunway, 47500 Selangor, Malaysia</div>")
        dev.setStyleSheet("background:white;border:1px solid #d5dfe6;border-radius:8px;padding:14px;")
        v.addWidget(dev)
        v.addWidget(_logo("sunway_fmls_sbmdc_banner.png", 900, 110, ""))
        foot = _muted(f"Developed at Sunway University, 2026. Built on open-source libraries: RDKit, "
                      "scikit-learn, XGBoost, LightGBM, Optuna, NumPy, pandas, Matplotlib and PyQt6. "
                      "Predictions are computational estimates and must be confirmed experimentally.")
        foot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(foot)
        v.addStretch(1)
        return self._scroll(inner)

    def closeEvent(self, event):  # noqa: N802
        if self._train is not None and self._train.isRunning():
            self._train.cancel()
            self._train.wait(3000)
        super().closeEvent(event)
