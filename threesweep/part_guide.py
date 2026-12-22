"""Looks for the outline of a part while it is being drawn, see cutout.py.

The search runs outside the UI thread and the preview takes over what it finds,
so the drag stays smooth. When the mouse is released, the finished strokes are
looked at once more, and the outline is stored with the part.
"""

import traceback
from dataclasses import replace

import numpy as np
from PyQt6.QtCore import QObject, QRunnable, pyqtSignal

from .cutout import find_part
from .geometry import project
from .model import mask_to_text
from .segmentation import MobileSam, SegmenterUnavailable
from .sweep import projected_outline


class _Signals(QObject):
    done = pyqtSignal(object)


class _Job(QRunnable):
    def __init__(self, fn, *args):
        super().__init__()
        self.signals, self.fn, self.args = _Signals(), fn, args

    def run(self):
        try:
            found = self.fn(*self.args)
        except Exception:  # a guide only: without it the part follows the edges
            traceback.print_exc()
            found = None
        self.signals.done.emit(found)


class PartGuide:
    def __init__(self, window):
        self.win = window
        self.on = True
        self.region = ""  # outline of the part that is being drawn, as text (see PartSpec.region)
        self.model_missing = False
        self._job = None
        self._drawing = 0  # number of the part that is being drawn; results for an earlier one are dropped

    def wanted(self):
        """Not on a plain background: there the outline is known without looking for it."""
        model = self.win.model
        return self.on and model.edge_map is not None and (model.edge_map.mask is None or model.mask is not None)

    def begin(self):
        """The first stroke of a part: load the model while the profile is being drawn."""
        self.region = ""
        self._drawing += 1
        if self.wanted() and self.win.segmenter is None and not self.model_missing:
            self._start(self._load, self._loaded, self.win.model.image)

    @staticmethod
    def _load(image):
        try:
            segmenter = MobileSam()
        except SegmenterUnavailable:  # find_part works without it
            return None
        segmenter.encode(image)
        return segmenter

    def _loaded(self, segmenter):
        self.model_missing = segmenter is None
        self.win.segmenter = self.win.segmenter or segmenter

    def follow(self, spec):
        """The axis has become longer."""
        if self._job is None and self.wanted():
            strokes = self._strokes(spec)
            if strokes is not None:
                number = self._drawing
                self._start(self._look, lambda region: self._found(number, region), *strokes, self.win.segmenter)

    def finish(self, spec):
        """The axis is complete."""
        self._drawing += 1  # what is still on its way knows only a part of the axis
        strokes = self._strokes(spec) if self.wanted() else None
        try:
            self.region = "" if strokes is None else self._look(*strokes, self.win.segmenter)
        except Exception:
            traceback.print_exc()
            self.region = ""

    def _strokes(self, spec):
        try:
            plain = self.win.model.build(replace(spec, region=""))
        except ValueError:  # the axis is still too short
            return None
        ring, centers = projected_outline(plain)[0], project(plain.centers)
        d = centers[min(4, len(centers) - 1)] - centers[0]
        across = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
        reach = float(np.abs((ring - ring.mean(axis=0)) @ across).max())
        ends = ring.mean(axis=0) + np.array([[-reach], [reach]]) * across
        return self.win.model.image, ends, spec.axis

    @staticmethod
    def _look(image, ends, axis, segmenter):
        mask = find_part(image, ends, axis, segmenter)
        return "" if mask is None else mask_to_text(mask)

    def _found(self, number, region):
        canvas = self.win.canvas
        if number == self._drawing and canvas.preview is not None:
            self.region = region or ""
            canvas.update_preview()
            canvas.update()

    def _start(self, fn, then, *args):
        job = self._job = _Job(fn, *args)  # kept until it reports back
        job.setAutoDelete(False)

        def done(found):
            self._job = None
            then(found)

        job.signals.done.connect(done)
        self.win.pool.start(job)
