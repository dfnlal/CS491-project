"""Undo and redo for everything a project file keeps. No Qt in here.

After each change the window calls `note`. A step holds the whole model as it
was then (the photo itself never changes), so every kind of change can be taken
back the same way, also ones made in the 3D view or with several photos.
"""

import copy
import time

from .files import work_state

LIMIT = 100
KEPT = ("results", "mask", "edge_map", "sensitivity", "fill_texture", "back_texture")  # replaced, never edited in place
EDITED = ("specs", "multiview")


class History:
    def __init__(self, model, restored=lambda: None):
        self.model, self.restored = model, restored
        self.drawing = lambda: False  # True: something half drawn takes the undo
        model.undo = self.undo
        self.reset()

    def reset(self):
        """Another photo or project was opened."""
        self.steps, self.at, self.open = [], 0, (None, 0.0)
        self._grouped = False
        self.steps.append(self._step())

    def _step(self):
        kept = {name: getattr(self.model, name) for name in KEPT}
        kept["results"] = list(kept["results"])
        return work_state(self.model), {**kept, **{name: copy.deepcopy(getattr(self.model, name)) for name in EDITED}}

    def note(self, series=None):
        """Remember the model as it is now, if it changed.

        series: changes of one kind that follow each other quickly, such as
        dragging a slider, are one step.
        """
        if self._grouped or work_state(self.model) == self.steps[self.at][0]:
            return
        now = time.monotonic()
        same = series is not None and self.open[0] == series and now - self.open[1] < 1.0 and self.at == len(self.steps) - 1
        self.steps[self.at + (0 if same else 1):] = [self._step()]
        self.steps = self.steps[-LIMIT:]
        self.at = len(self.steps) - 1
        self.open = (series, now)

    def __enter__(self):
        """`with history:` makes one step of everything that happens inside."""
        self.note()
        self._grouped = True
        return self

    def __exit__(self, *error):
        self._grouped = False
        self.note()

    def join(self, n):
        """Make one step of the last change and the n before it."""
        n = min(n, self.at - 1)
        if n > 0:
            del self.steps[self.at - n:self.at]
            self.at -= n

    def can_undo(self):
        return self.at > 0 or work_state(self.model) != self.steps[self.at][0]

    def can_redo(self):
        return self.at < len(self.steps) - 1

    def undo(self):
        if self.drawing():
            return True
        self.note()
        return self._go(self.at - 1)

    def redo(self):
        return self._go(self.at + 1)

    def _go(self, at):
        if not 0 <= at < len(self.steps):
            return False
        self.at, self.open = at, (None, 0.0)
        state = dict(self.steps[at][1])
        state.update({name: copy.deepcopy(state[name]) for name in EDITED}, results=list(state["results"]))
        vars(self.model).update(state)
        self.restored()
        return True
