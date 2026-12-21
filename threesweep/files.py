"""Keeping the user's work safe (NFR23, NFR24). No Qt in here."""

import json
import os
import tempfile
import zlib
from pathlib import Path


def write_text_safely(path, text):
    """Write a file completely or not at all.

    The text goes to a temporary file next to the target, which then takes
    its place. If the disk is full, the previous file is still intact.
    """
    path = Path(path)
    if path.is_symlink():
        path = path.resolve()
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(temp, path.stat().st_mode & 0o777 if path.exists() else 0o644)
        except OSError:
            pass  # e.g. a drive without permissions
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def parts_in_file(path):
    """Number of parts a project file lists, readable or not."""
    return len(json.loads(Path(path).read_text(encoding="utf-8"))["parts"])


def work_state(model):
    """Fingerprint of everything in the model that a project file keeps."""
    mask = None if model.mask is None else zlib.crc32(model.mask.tobytes())
    return json.dumps([
        model.image_path, model.sensitivity, model.fill_texture, model.back_texture, mask,
        [spec.to_dict() for spec in model.specs], model.multiview.to_dict(),
    ], sort_keys=True)
