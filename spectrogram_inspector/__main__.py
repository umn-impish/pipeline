import os
import sys

os.environ.setdefault("QT_API", "pyside6")
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from .window import InspectorWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    pg.setConfigOptions(imageAxisOrder="col-major", antialias=False)
    win = InspectorWindow(sys.argv[1:])
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
