"""Fetch the Linux x86_64, CPython 3.10, cu12, Torch 2.10, C++11 ABI wheel."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

VERSION = "1.6.2.post1"
TAG = "cp310-cp310-linux_x86_64.whl"
URL = (
    f"https://github.com/Dao-AILab/causal-conv1d/releases/download/v{VERSION}/"
    f"causal_conv1d-{VERSION}+cu12torch2.10cxx11abiTRUE-{TAG}"
)
SHA256 = "659bb399a79bfcab771e7af355df64bdc29458c308321d7711b4363c0ca89345"


def fetch(directory):
    directory.mkdir(exist_ok=True, parents=True)
    target = directory / f"causal_conv1d-{VERSION}-{TAG}"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / "download"
        with urlopen(URL, timeout=120) as response, path.open("wb") as file:
            shutil.copyfileobj(response, file, 1 << 20)
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != SHA256:
            raise ValueError("causal-conv1d download failed SHA-256 verification")
        path.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(fetch(parser.parse_args().directory))
