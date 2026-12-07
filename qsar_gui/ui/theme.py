"""Sunway University blue / white theme."""
SUNWAY_BLUE = "#07538a"
SUNWAY_DARK = "#063e66"
MUTED = "#5b6b76"

STYLESHEET = f"""
QWidget {{ font-size: 13px; color: #1f2d36; }}
QMainWindow, QWidget#page {{ background: #f5f8fa; }}
QTabWidget::pane {{ border: 1px solid #d5dfe6; background: #ffffff; border-radius: 6px; }}
QTabBar::tab {{ background: #e8eef2; color: #33505f; padding: 8px 16px; margin-right: 2px;
               border-top-left-radius: 6px; border-top-right-radius: 6px; }}
QTabBar::tab:selected {{ background: {SUNWAY_BLUE}; color: white; font-weight: 600; }}
QGroupBox {{ border: 1px solid #d5dfe6; border-radius: 6px; margin-top: 14px; padding: 10px;
            background: #ffffff; font-weight: 600; color: {SUNWAY_BLUE}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; }}
QPushButton {{ background: {SUNWAY_BLUE}; color: white; border: none; border-radius: 5px;
              padding: 7px 16px; font-weight: 600; }}
QPushButton:hover {{ background: {SUNWAY_DARK}; }}
QPushButton:disabled {{ background: #a9b8c2; }}
QPushButton#secondary {{ background: #e8eef2; color: {SUNWAY_BLUE}; }}
QPushButton#secondary:hover {{ background: #d5dfe6; }}
QPushButton#danger {{ background: #c0392b; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit, QListWidget,
QTableWidget, QTextBrowser {{ background: white; border: 1px solid #c9d5dd; border-radius: 4px;
                             padding: 4px; }}
QProgressBar {{ border: 1px solid #c9d5dd; border-radius: 4px; text-align: center; height: 18px; }}
QProgressBar::chunk {{ background: {SUNWAY_BLUE}; }}
QLabel#h1 {{ font-size: 22px; font-weight: 800; color: {SUNWAY_BLUE}; }}
QLabel#h2 {{ font-size: 16px; font-weight: 700; color: {SUNWAY_BLUE}; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#status {{ color: {MUTED}; font-size: 12px; }}
QHeaderView::section {{ background: #e8eef2; padding: 4px; border: none; font-weight: 600; }}
"""
