"""Download the AI model files (about 145 MB).

Select object: MobileSAM, https://github.com/ChaoningZhang/MobileSAM (Apache 2.0),
ONNX export from https://huggingface.co/Acly/MobileSAM
Suggest depth: Depth Anything V2 Small (Apache 2.0),
ONNX export from https://huggingface.co/onnx-community/depth-anything-v2-small
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from threesweep.depth import DEPTH_FILE  # noqa: E402
from threesweep.segmentation import DECODER_FILE, ENCODER_FILE, MODEL_DIR  # noqa: E402

SAM = "https://huggingface.co/Acly/MobileSAM/resolve/main/"
FILES = {
    ENCODER_FILE: (SAM + ENCODER_FILE, "580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749"),
    DECODER_FILE: (SAM + DECODER_FILE, "93915fc7c993ab9d59ab8c9ccd3bce37f7509c81ab4150a74abd4d2abbd8570d"),
    DEPTH_FILE: (
        "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx",
        "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
    ),
}


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    for name, (url, expected) in FILES.items():
        target = MODEL_DIR / name
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            print(f"{name}: already there")
            continue
        print(f"{name}: downloading...")
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            sys.exit(f"{name}: checksum does not match, file not saved")
        target.write_bytes(data)
        print(f"{name}: saved ({len(data) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
