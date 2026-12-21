"""Preview the parts proposed for an image, before the app shows them.

    python tools/propose_parts.py samples/bottle_with_cap.png
    python tools/propose_parts.py photo.jpg --click 320,240   (background not plain)
    python tools/propose_parts.py samples/bottle_with_cap.png --no-ai

Writes exports/<name>_parts.png with each proposed part in its own color
and number, and prints each part's area, status, best shape and contacts.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from threesweep.app import PART_COLORS  # noqa: E402
from threesweep.edges import EdgeMap, load_image_alpha  # noqa: E402
from threesweep.fitting import fit_part  # noqa: E402
from threesweep.foreground import resolve_foreground  # noqa: E402
from threesweep.proposals import propose_parts  # noqa: E402
from threesweep.segmentation import MobileSam, SegmenterUnavailable  # noqa: E402

UNRESOLVED_COLOR = (160, 160, 160)


def bgr(hex_color):
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (4, 2, 0))


def label_point(mask):
    """The point deepest inside the region, where its number goes."""
    dt = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(np.argmax(dt), dt.shape)
    return int(x), int(y)


def preview(image, regions):
    out = image.copy()
    kernel = np.ones((3, 3), np.uint8)
    for i, r in enumerate(regions):
        color = UNRESOLVED_COLOR if r.status != "part" else bgr(PART_COLORS[i % len(PART_COLORS)])
        out[r.mask] = (0.45 * np.array(color) + 0.55 * out[r.mask]).astype(np.uint8)
        m = r.mask.astype(np.uint8)
        out[(cv2.dilate(m, kernel) > 0) & ~(cv2.erode(m, kernel) > 0)] = color
    for i, r in enumerate(regions):
        text = str(i + 1) if r.status == "part" else "?"
        x, y = label_point(r.mask)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        org = (x - w // 2, y + h // 2)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Preview the parts proposed for an image.")
    ap.add_argument("image")
    ap.add_argument("--click", help="x,y of a point on the object, when its background is not plain")
    ap.add_argument("--no-ai", action="store_true", help="run as if the AI models were not installed")
    args = ap.parse_args(argv)

    image, alpha = load_image_alpha(args.image)
    segmenter = None
    if not args.no_ai:
        try:
            segmenter = MobileSam()
        except SegmenterUnavailable:
            pass
    selection = None
    if args.click:
        if segmenter is None:
            sys.exit("--click needs the AI models. Run:  python tools/download_models.py")
        x, y = (float(v) for v in args.click.split(","))
        selection = segmenter.segment(image, [(x, y)], [1])
    fg = resolve_foreground(image, selection, alpha)
    if fg is None:
        sys.exit("The background is not one plain color, so the object is unclear. "
                 "Run again with --click X,Y on the object.")

    start = time.perf_counter()
    edge_map = EdgeMap(image)
    props = propose_parts(image, fg.mask, segmenter, edge_map)
    took = time.perf_counter() - start
    parts = props.parts
    print(f"Object found from: {fg.source}. {len(parts)} part(s), {len(props.regions) - len(parts)} unresolved area(s). "
          f"{props.prompts} AI prompts, {took:.1f} s.")
    if props.message:
        print(props.message)
    total = props.foreground.sum()
    for i, r in enumerate(props.regions):
        shape = "-"
        if r.status == "part":
            others = [o.mask for o in props.regions if o is not r]
            fit = fit_part(r.mask, edge_map, np.any(others, axis=0) if others else None)
            shape = f"{fit.best.label()} ({fit.status})" if fit.best else "no round or box shape fits"
        touches = ", ".join(f"{j + 1} ({n} px)" for j, n in sorted(r.contacts.items())) or "nothing"
        name = str(i + 1) if r.status == "part" else "?"
        print(f"  {name}. {r.status:<10} area {r.area} px ({r.area / total:.0%}) | {shape} | touches {touches}")

    out = ROOT / "exports" / f"{Path(args.image).stem}_parts.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imencode(".png", preview(image, props.regions))[1].tofile(str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
