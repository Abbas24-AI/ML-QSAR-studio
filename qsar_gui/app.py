"""ML-QSAR Studio - desktop application entry point."""
from __future__ import annotations

import os
import sys


def main() -> None:
    from PyQt6.QtGui import QIcon
    from PyQt6.QtWidgets import QApplication

    from . import __app_name__
    from .ui.main_window import MainWindow
    from .ui.resources import asset
    from .ui.theme import STYLESHEET

    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setOrganizationName("Sunway University")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)
    if os.path.exists(asset("app_icon.png")):
        app.setWindowIcon(QIcon(asset("app_icon.png")))
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
