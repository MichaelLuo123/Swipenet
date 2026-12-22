"""Fetch only the pinned portions of FUTO used by this milestone."""

import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

REVISION = "d71bf5fd7f45b3e7c2ed2d76a21b0dbd3b4ba566"
BASE = f"https://huggingface.co/datasets/futo-org/swipe.futo.org/resolve/{REVISION}"
RAW = Path("data/raw")
# name on disk -> upstream path, byte limit for prefixes, expected SHA-256
FILES = {
    "FUTO-LICENSE": (
        "LICENSE", None,
        "60968505ce2909b45997d104b678eb42474d47174924338cd0fa652abe0fff60",
    ),
    "qwerty.json": (
        "swipe-5/layouts/qwerty.json", None,
        "1965ecd59c9e4bff89446bb56ff3a2d0070b16eeae4ce424ce08b06ed6864632",
    ),
    "train.prefix": (
        "train.jsonl", 32 * 1024**2,
        "65016778006449e54f6727a7bb5e922b6b748f109e55b2cffa24891c41439330",
    ),
    "dev.prefix": (
        "dev.jsonl", 8 * 1024**2,
        "341314bab9d53bc45e8c40957d443ba09d4d08cd359e33a63e3733f529410457",
    ),
}


def verify(path: Path, files: dict = FILES) -> None:
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != files[path.name][2]:
        raise ValueError(f"Checksum mismatch for {path}. Move it aside and rerun the fetch.")


def fetch(directory: Path = RAW, files: dict = FILES) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (remote, limit, _) in files.items():
        dest = directory / name
        if not dest.exists():
            with TemporaryDirectory(dir=directory) as tmp:
                part = Path(tmp) / name
                cmd = [
                    "curl", "-fsSL", "--proto", "=https", "--retry", "2",
                    "--max-time", "180", "--max-filesize", str(limit or 65536),
                ]
                if limit:
                    cmd += ["--range", f"0-{limit - 1}"]
                subprocess.run(cmd + [f"{BASE}/{remote}", "-o", str(part)], check=True)
                verify(part, files)
                part.replace(dest)
        else:
            verify(dest, files)
        print(f"Verified {dest}")


if __name__ == "__main__":
    fetch()
