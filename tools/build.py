# SPDX-License-Identifier: GPL-3.0-or-later
"""Package Portrait Lab using Python 3.11 or newer."""
import hashlib
import io
import json
import os
from pathlib import Path
import tomllib
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "portrait_lab"
CACHE = Path(os.environ.get("PORTRAIT_LAB_CACHE", ROOT / ".cache"))
WHEEL = "mediapipe-1.5.0-py3-none-win_amd64.whl"
WHEEL_HASH = "7e259ee37ddbdfa3acf9f76f45d30ba366c78ac22c31093a0eeaaf05113eada7"
MODEL = "face_landmarker.task"
MODEL_HASH = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/" + MODEL


def download(url):
    print("Fetching", url)
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def dependency(name, expected, url=None):
    path = CACHE / name
    if path.exists():
        data = path.read_bytes()
    else:
        if url is None:
            package = json.loads(download("https://pypi.org/pypi/mediapipe/1.5.0/json"))
            url = next(item["url"] for item in package["urls"] if item["filename"] == name)
        data = download(url)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}. Check the file in {CACHE}.")
    if not path.exists():
        path.write_bytes(data)
    return data


def build():
    CACHE.mkdir(exist_ok=True, parents=True)
    manifest = tomllib.loads((SOURCE / "blender_manifest.toml").read_text(encoding="utf-8"))
    version = manifest["version"]
    out = ROOT / "dist" / f"portrait_lab-{version}-windows-x64.zip"
    out.parent.mkdir(exist_ok=True)
    files = {name: (SOURCE / name).read_bytes() for name in (
        "blender_manifest.toml", "__init__.py", "worker.py", "model.py", "human.npz", "CREDITS.txt"
    )}
    files["COPYING"] = (ROOT / "LICENSE").read_bytes()
    files[MODEL] = dependency(MODEL, MODEL_HASH, MODEL_URL)
    with zipfile.ZipFile(io.BytesIO(dependency(WHEEL, WHEEL_HASH))) as wheel:
        names = (ROOT / "tools/mediapipe-files.txt").read_text().splitlines()
        for name in names:
            # Avoid importing unrelated drawing, audio, and video dependencies.
            if name.endswith("/__init__.py"):
                files[name] = b"# Trimmed initializer for standalone face inference\n"
            else:
                files[name] = wheel.read(name)
        for notice in ("NOTICE", "LICENSE"):
            files["licenses/" + notice] = wheel.read("mediapipe-1.5.0.dist-info/licenses/" + notice)
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
