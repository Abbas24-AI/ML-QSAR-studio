"""Thin entry point used by the GUI worker and the command line."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from .config import QSARConfig
from .io_utils import ensure_dir
from .pipeline import train_full


def run_pipeline(config: QSARConfig,
                 log_cb: Optional[Callable[[str], None]] = None,
                 progress_cb: Optional[Callable[[int, str], None]] = None,
                 cancel_cb: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    config.validate()
    ensure_dir(config.output_dir)
    return train_full(config, log_cb=log_cb, progress_cb=progress_cb, cancel_cb=cancel_cb)
