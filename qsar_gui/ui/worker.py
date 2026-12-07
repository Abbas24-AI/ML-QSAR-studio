"""Background threads so the window stays responsive."""
from __future__ import annotations

import traceback
from typing import List, Optional

from PyQt6.QtCore import QThread, pyqtSignal

from ..backend.config import QSARConfig


class TrainThread(QThread):
    log = pyqtSignal(str)
    progress = pyqtSignal(int, str)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, config: QSARConfig):
        super().__init__()
        self.config = config
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            from ..backend.pipeline_runner import run_pipeline
            res = run_pipeline(self.config, log_cb=self.log.emit,
                               progress_cb=lambda p, t: self.progress.emit(p, t),
                               cancel_cb=lambda: self._cancel)
            slim = {"output_dir": res["output_dir"], "figures": res["figures"],
                    "meta": res["meta"], "summary": res["summary"]}
            self.finished_ok.emit(slim)
        except Exception as exc:  # noqa: BLE001
            if self._cancel or type(exc).__name__ == "Cancelled":
                self.failed.emit("Cancelled by user.")
            else:
                self.failed.emit(f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}")


class PredictThread(QThread):
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, model_path: str, smiles: List[str], ids: Optional[List[str]] = None):
        super().__init__()
        self.model_path, self.smiles, self.ids = model_path, smiles, ids

    def run(self) -> None:
        try:
            from ..backend.predictor import predict_from_smiles
            self.finished_ok.emit(predict_from_smiles(self.model_path, self.smiles, self.ids))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")
