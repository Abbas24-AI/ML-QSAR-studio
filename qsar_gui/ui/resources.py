"""Locate bundled files (logos, manual) in a source checkout or a PyInstaller build."""
from __future__ import annotations

import os
import sys


def base_dir() -> str:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, "qsar_gui")          # type: ignore[attr-defined]
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def asset(name: str) -> str:
    return os.path.join(base_dir(), "assets", name)


def manual_path() -> str:
    for cand in (os.path.join(base_dir(), "MANUAL.md"),
                 os.path.join(os.path.dirname(base_dir()), "MANUAL.md")):
        if os.path.exists(cand):
            return cand
    return ""
