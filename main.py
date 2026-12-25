import multiprocessing
import sys

from PySide6.QtWidgets import QApplication

from apsim.gui import MainWindow

if __name__ == "__main__":
    multiprocessing.freeze_support()
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
