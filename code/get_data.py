"""Fetch both original course archives from the group release and verify before use."""
import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen
from setup_data import DATA, setup

URL = "https://github.com/geniusLouis/PJ4/releases/download/course-data/"


def fetch(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for line in (DATA / "archives.sha256").read_text().splitlines():
        digest, name = line.split()
        dst = folder / name
        work = dst if dst.exists() else folder / (name + ".part")
        if work != dst:
            print("Downloading", name, flush=True)
            with urlopen(URL + name, timeout=120) as src, work.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024*1024)
        with work.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch: {work}. Check your download before retrying.")
        if dst != work:
            work.replace(dst)
        print("Verified", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DATA.parent / "downloads")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    fetch(args.folder)
    if not args.download_only:
        setup(args.folder, DATA / "raw")
