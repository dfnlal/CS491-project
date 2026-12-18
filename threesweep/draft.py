"""A draft of proposed parts, before the artist accepts them (pipeline step E).

Qt-free. A draft holds one region per proposed part, the sweep candidates
fitted to it (best first) and which regions touch. Accepting writes the
chosen sweeps into the model as one undo step. Parts are added largest
first, and a part that touches an already added part comes before one
that does not, so a cap is attached to its bottle rather than the other
way round.
"""

import copy
from dataclasses import dataclass, field

import cv2
import numpy as np

from .fitting import fit_part
from .model import PartSpec, attach_depth, mask_to_text, new_part_id


@dataclass
class ProposedPart:
    id: str
    mask: np.ndarray
    color: int
    candidates: list = field(default_factory=list)  # fitting.Candidate, best first
    chosen: int = 0
    status: str = "ok"  # ok, review, unresolved, excluded
    contacts: list = field(default_factory=list)  # ids of parts this one touches
    fitted: bool = False
    hold_status: bool = False  # a leftover region stays unresolved after fitting
    anchor: tuple = (0.0, 0.0)  # image point for the number label

    @property
    def chosen_candidate(self):
        if not self.candidates or not (0 <= self.chosen < len(self.candidates)):
            return None
        return self.candidates[self.chosen]


def label_point(mask):
    """The point deepest inside the region, where its number is drawn."""
    dt = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return float(x), float(y)


def part_caption(part, number):
    """List text: "Part 2 · round section · straight axis · constant size"."""
    if part.status == "excluded":
        return f"Part {number} · excluded"
    if not part.fitted:
        return f"Part {number} · fitting..."
    cand = part.chosen_candidate
    shape = cand.label() if cand is not None else "no sweep"
    if part.status == "review":
        shape += " · review"
    elif part.status == "unresolved":
        shape += " · unresolved"
    return f"Part {number} · {shape}"


@dataclass
class Draft:
    parts: list
    message: str = ""
    shown: dict = field(default_factory=dict)  # part id -> attached SweepResult

    def part(self, part_id):
        return next((p for p in self.parts if p.id == part_id), None)

    def index_of(self, part_id):
        return next((i for i, p in enumerate(self.parts) if p.id == part_id), None)

    @classmethod
    def from_proposals(cls, proposals, model):
        """One proposed part per region. Colors continue the model's palette."""
        start = model.next_color()
        parts = []
        for i, region in enumerate(proposals.regions):
            parts.append(ProposedPart(
                id=new_part_id(),
                mask=region.mask,
                color=start + i,
                status="unresolved" if region.status != "part" else "ok",
                hold_status=region.status != "part",
                anchor=label_point(region.mask),
            ))
        ids = [p.id for p in parts]
        for part, region in zip(parts, proposals.regions):
            part.contacts = [ids[j] for j in region.contacts if j < len(ids)]
        return cls(parts, proposals.message)

    def attachment_order(self):
        """Largest first; then parts that touch an already chosen part."""
        remaining = list(self.parts)
        ordered = []
        while remaining:
            if ordered:
                placed = {p.id for p in ordered}
                touching = [p for p in remaining if any(c in placed for c in p.contacts)]
                pool = touching or remaining
            else:
                pool = remaining
            nxt = max(pool, key=lambda p: int(p.mask.sum()))
            ordered.append(nxt)
            remaining.remove(nxt)
        return ordered

    def fit(self, part, edge_map):
        """Fit one part. Other parts' pixels are not counted against it."""
        others = [p.mask for p in self.parts if p is not part]
        exclude = np.any(others, axis=0) if others else None
        fit = fit_part(part.mask, edge_map, exclude)
        part.candidates = fit.candidates
        part.fitted = True
        part.chosen = 0
        if part.status != "excluded" and not part.hold_status:
            part.status = fit.status if fit.candidates else "unresolved"
        return fit

    def preview_results(self):
        """(results, ids) of the parts that have a sweep, attached in order.

        The cached candidate is copied: attaching moves it in depth, and the
        candidate itself stays as fitted.
        """
        results, ids = [], []
        for part in self.attachment_order():
            if part.status == "excluded":
                continue
            cand = part.chosen_candidate
            if cand is None or cand.result is None:
                continue
            result = copy.deepcopy(cand.result)
            attach_depth(result, results)
            results.append(result)
            ids.append(part.id)
        self.shown = dict(zip(ids, results))
        return results, ids

    def accept(self, model, only_id=None):
        """Add the chosen sweeps to the model as one undo step.

        only_id: add just that part. Excluded parts and parts with no sweep
        are skipped. Returns the ids that were added.
        """
        take = []
        for part in self.attachment_order():
            if part.status == "excluded" or part.chosen_candidate is None:
                continue
            if only_id is not None and part.id != only_id:
                continue
            take.append(part)
        if not take:
            return []
        model.checkpoint()
        added = []
        for part in take:
            spec = PartSpec(
                **part.chosen_candidate.spec_fields(),
                id=part.id,
                source="proposed",
                color=part.color,
                mask=mask_to_text(part.mask),
            )
            try:
                model.add_part(spec, record=False)
            except ValueError:
                continue
            added.append(part.id)
        if not added:
            model.history.pop()
            return []
        self.parts = [p for p in self.parts if p.id not in added]
        return added
