# -*- coding: utf-8 -*-
"""
The window to align by eye, opened from the notebook:

    bench.align()

The ZELDA camera and the science camera, live, each with its exposure, and the ZELDA mask
moved by steps. The cell of the notebook waits while the window is open: close it to go on.

Nothing else changes: the SLM keeps its command, and the bench keeps its exposure, its dark and
its registration. The focal mask of the coronagraph is moved by hand, in front of the science camera.

It needs Qt (PyQt5 on the bench PC) and pyqtgraph, like the GUI of the bench.
"""
import importlib
import os
import traceback

import numpy as np

from . import config

# Qt: PyQt5 on the bench PC
QT_LIB = None
for _name in ('PyQt5', 'PySide2', 'PySide6'):
    try:
        QtCore = importlib.import_module(_name + '.QtCore')
        QtWidgets = importlib.import_module(_name + '.QtWidgets')
        QT_LIB = _name
        break
    except ImportError:
        continue
if QT_LIB is None:
    raise ImportError('bench.align() needs Qt: install PyQt5.')
os.environ['PYQTGRAPH_QT_LIB'] = QT_LIB                         # pyqtgraph must use the same Qt

import pyqtgraph as pg                                          # noqa: E402

Signal = getattr(QtCore, 'pyqtSignal', None) or QtCore.Signal   # its name in PyQt5, in PySide
pg.setConfigOptions(imageAxisOrder='row-major')                 # image[row, column], as numpy

LIVE_MS = 50                                                    # the pause between two live frames
STEP_MM = 0.005                                                 # 5 µm, the first step of the ZELDA mask


class View(QtWidgets.QWidget):
    """One camera: its image, its highest value, its exposure and its Live box."""

    def __init__(self, title, exposure_ms, decimals, live, log_scale):
        super().__init__()
        self.log_scale = log_scale
        self.first = True
        # 1. the image, with the zoom and the levels of pyqtgraph
        self.image = pg.ImageView()
        self.image.ui.roiBtn.hide()
        self.image.ui.menuBtn.hide()
        self.image.getView().invertY(False)                     # pixel (0, 0) at the bottom left
        # 2. the numbers and the settings under it
        self.numbers = QtWidgets.QLabel('no image yet')
        self.exposure = QtWidgets.QDoubleSpinBox()
        self.exposure.setDecimals(decimals)
        self.exposure.setRange(10 ** -decimals, 10000)            # ms
        self.exposure.setValue(exposure_ms)
        self.exposure.setSuffix(' ms')
        self.live = QtWidgets.QCheckBox('Live')
        self.live.setChecked(live)
        settings = QtWidgets.QHBoxLayout()
        settings.addWidget(QtWidgets.QLabel('Exposure'))
        settings.addWidget(self.exposure)
        settings.addWidget(self.live)
        settings.addStretch(1)
        settings.addWidget(self.numbers)
        column = QtWidgets.QVBoxLayout(self)
        column.addWidget(QtWidgets.QLabel('<b>' + title + '</b>'))
        column.addWidget(self.image, 1)
        column.addLayout(settings)

    def show_image(self, data):
        """Shows one frame, in ADU; the levels follow each frame."""
        shown = data
        if self.log_scale:
            shown = np.log10(np.clip(data - np.median(data), 1.0, None))        # the background is the median
        low, high = float(shown.min()), float(shown.max())
        if high <= low:
            high = low + 1.0
        self.image.setImage(shown, autoRange=self.first, autoLevels=False, levels=(low, high),
                            autoHistogramRange=True)
        self.first = False                                      # the zoom chosen with the mouse stays
        self.numbers.setText('max {:.0f} ADU'.format(float(data.max())))


class Window(QtWidgets.QWidget):
    """The two cameras side by side, and the ZELDA mask under them."""

    closed = Signal()

    def __init__(self, bench):
        super().__init__()
        self.bench = bench
        self.setWindowTitle('MITHiC: align')
        # 1. the two cameras; the science camera starts at the exposure of the bench
        self.zelda = View('ZELDA camera', config.ZELDA_EXPOSURE_MS, 1, live=True, log_scale=False)
        self.science = View('Science camera (log, turned as in the GUI)', bench.exposure_ms, 0, live=False,
                            log_scale=True)
        cameras = QtWidgets.QHBoxLayout()
        cameras.addWidget(self.zelda, 1)
        cameras.addWidget(self.science, 1)
        # 2. the ZELDA mask: its position, the step, one button per direction
        self.position = QtWidgets.QLabel('position not read')
        self.step = QtWidgets.QDoubleSpinBox()
        self.step.setDecimals(4)
        self.step.setRange(0.0001, 1.0)
        self.step.setSingleStep(0.001)
        self.step.setValue(STEP_MM)
        self.step.setSuffix(' mm')
        mask = QtWidgets.QHBoxLayout()
        mask.addWidget(QtWidgets.QLabel('<b>ZELDA mask</b>'))
        mask.addWidget(self.position)
        mask.addSpacing(20)
        mask.addWidget(QtWidgets.QLabel('Step'))
        mask.addWidget(self.step)
        for text, dx, dy in (('x -', -1, 0), ('x +', +1, 0), ('y -', 0, -1), ('y +', 0, +1)):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(lambda _checked=False, dx=dx, dy=dy: self.move_mask(dx, dy))
            mask.addWidget(button)
        mask.addStretch(1)
        # 3. the last error, in one line (the whole of it is printed in the notebook)
        self.message = QtWidgets.QLabel('')
        self.message.setStyleSheet('color: #c0392b')
        column = QtWidgets.QVBoxLayout(self)
        column.addLayout(cameras, 1)
        column.addLayout(mask)
        column.addWidget(self.message)
        # 4. the live views: one frame of each camera, then a pause, and again
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(LIVE_MS)
        self.timer.timeout.connect(self.live_frames)
        self.timer.start()
        self.move_mask(0, 0)                                    # reads the position of the mask

    def live_frames(self):
        try:
            if self.zelda.live.isChecked():
                self.zelda.show_image(self.bench.zelda_image(self.zelda.exposure.value()))
            if self.science.live.isChecked():
                image = self.bench.live_image(self.science.exposure.value())
                self.science.show_image(np.rot90(image, -1))    # turned as in the GUI of the bench
        except Exception:                                       # show it and stop asking for frames
            self.zelda.live.setChecked(False)
            self.science.live.setChecked(False)
            self.failed()

    def move_mask(self, dx, dy):
        try:
            step = self.step.value()
            position = self.bench.move_zelda(dx * step, dy * step)
            self.position.setText('({:.4f}, {:.4f}, {:.4f}) mm'.format(*position))
            self.message.setText('')
        except Exception:
            self.failed()

    def failed(self):
        traceback.print_exc()                                   # the whole error, in the notebook
        self.message.setText(traceback.format_exc().strip().split('\n')[-1])

    def closeEvent(self, event):
        self.timer.stop()
        print('ZELDA mask at ' + self.position.text())
        self.closed.emit()
        event.accept()


_application = None                                             # kept alive between two windows


def open_window(bench):
    """Opens the window on a RealBench and waits until it is closed."""
    global _application
    _application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = Window(bench)
    waiting = QtCore.QEventLoop()                               # runs the window, with or without a Qt loop already there
    window.closed.connect(waiting.quit)
    window.showMaximized()
    window.raise_()                                             # in front of the browser of the notebook
    window.activateWindow()
    (getattr(waiting, 'exec_', None) or waiting.exec)()
