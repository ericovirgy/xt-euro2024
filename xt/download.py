"""Download the pinned StatsBomb open data and record a SHA-256 manifest.

Existing files are never overwritten. `--verify` checks them against the manifest.
"""

import argparse
import hashlib
import json
import logging
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import COMPETITION_ID, DEFAULT_DATA, OPEN_DATA_COMMIT, ROOT, SEASON_ID

log = logging.getLogger(__name__)
BASE = f"https://raw.githubusercontent.com/statsbomb/open-data/{OPEN_DATA_COMMIT}/data"
MANIFEST = ROOT / "data_manifest.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fetch(url, dest):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as resp:
        payload = resp.read()
    json.loads(payload)  # refuse truncated or non-JSON content
    tmp.write_bytes(payload)
    tmp.replace(dest)


def download(data_dir=DEFAULT_DATA):
    data_dir = Path(data_dir)
    _fetch(f"{BASE}/matches/{COMPETITION_ID}/{SEASON_ID}.json", data_dir / "matches.json")
    ids = [m["match_id"] for m in json.loads((data_dir / "matches.json").read_text())]
    jobs = [
        (f"{BASE}/{kind}/{i}.json", data_dir / kind / f"{i}.json")
        for kind in ("events", "lineups")
        for i in ids
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda j: _fetch(*j), jobs))
    log.info("data ready: %d matches", len(ids))


def data_files(data_dir):
    data_dir = Path(data_dir)
    files = [data_dir / "matches.json"]
    for kind in ("events", "lineups"):
        files += sorted((data_dir / kind).glob("*.json"))
    return files


def write_manifest(data_dir=DEFAULT_DATA, path=MANIFEST):
    data_dir = Path(data_dir)
    hashes = {str(f.relative_to(data_dir)): sha256(f) for f in data_files(data_dir)}
    Path(path).write_text(
        json.dumps({"commit": OPEN_DATA_COMMIT, "files": hashes}, indent=1) + "\n"
    )


def verify(data_dir=DEFAULT_DATA, path=MANIFEST):
    """Return the list of files that are missing or differ from the manifest."""
    data_dir = Path(data_dir)
    expected = json.loads(Path(path).read_text())["files"]
    return [
        name
        for name, digest in expected.items()
        if not (data_dir / name).exists() or sha256(data_dir / name) != digest
    ]


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        bad = verify(a.data)
        if bad:
            raise SystemExit(f"{len(bad)} files missing or changed, first: {bad[:3]}")
        log.info("all files match the manifest")
    else:
        download(a.data)
        if not MANIFEST.exists():
            write_manifest(a.data)
        bad = verify(a.data)
        if bad:
            raise SystemExit(f"downloaded data differs from the manifest: {bad[:3]}")


if __name__ == "__main__":
    main()
