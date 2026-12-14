#!/usr/bin/env python3
"""Download / prepare datasets into a data root.

  python scripts/download_data.py --data-root data                    # all three
  python scripts/download_data.py --datasets wtq,tabfact
  python scripts/download_data.py --bundle data_bundle                # copy bundled data first
  python scripts/download_data.py --bundle prepmem_data.zip           # ... or from a zip

With --bundle, every dataset sub-directory found in the bundle (directory or zip whose
top level, or single top-level folder, contains e.g. ``tabfact/``) is copied into the
data root first; datasets still missing are then downloaded. Downloads are idempotent.
Exit code 1 if any requested dataset is unavailable afterwards.
"""
import argparse
import logging
import os
import shutil
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prepmem.datasets import DATASETS, get_dataset  # noqa: E402

log = logging.getLogger("download_data")

SUBDIRS = ("WikiTableQuestions", "tabfact", "tablebench")


def _bundle_base(path: str) -> str:
    """Directory inside ``path`` that holds the dataset sub-directories."""
    if any(os.path.isdir(os.path.join(path, s)) for s in SUBDIRS):
        return path
    entries = [e for e in os.listdir(path) if not e.startswith((".", "__MACOSX"))]
    if len(entries) == 1 and os.path.isdir(os.path.join(path, entries[0])):
        return _bundle_base(os.path.join(path, entries[0]))
    return path


def install_bundle(bundle: str, data_root: str) -> list[str]:
    """Copy dataset sub-directories from a bundle dir/zip into data_root (existing
    files are kept). Returns the sub-directories copied."""
    tmp = None
    try:
        if os.path.isfile(bundle) and zipfile.is_zipfile(bundle):
            tmp = tempfile.mkdtemp(prefix="prepmem_bundle_")
            with zipfile.ZipFile(bundle) as zf:
                base = os.path.abspath(tmp)
                for m in zf.namelist():
                    target = os.path.abspath(os.path.join(tmp, m))
                    if not target.startswith(base + os.sep) and target != base:
                        raise ValueError(f"unsafe path in zip: {m}")
                zf.extractall(tmp)
            src = _bundle_base(tmp)
        elif os.path.isdir(bundle):
            src = _bundle_base(bundle)
        else:
            raise FileNotFoundError(f"bundle not found: {bundle}")
        copied = []
        for s in SUBDIRS:
            sp = os.path.join(src, s)
            if os.path.isdir(sp):
                shutil.copytree(sp, os.path.join(data_root, s), dirs_exist_ok=True)
                copied.append(s)
        return copied
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download PrepMem datasets.")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--datasets", default="all",
                    help=f"comma-separated subset of {','.join(DATASETS)} or 'all'")
    ap.add_argument("--bundle", default=None, help="data bundle directory or zip to copy first")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    names = DATASETS if a.datasets == "all" else tuple(
        x.strip() for x in a.datasets.split(",") if x.strip())
    bad = [n for n in names if n not in DATASETS]
    if bad:
        ap.error(f"unknown dataset(s) {bad}; choose from {DATASETS}")
    os.makedirs(a.data_root, exist_ok=True)
    if a.bundle:
        copied = install_bundle(a.bundle, a.data_root)
        log.info("copied from bundle: %s", ", ".join(copied) or "(nothing)")

    failed = []
    for n in names:
        ds = get_dataset(n, a.data_root)
        try:
            if ds.available():
                log.info("%s: already available in %s", n, ds.root)
            else:
                ds.download()
        except Exception as e:  # noqa: BLE001 - keep going with other datasets
            log.error("%s: download failed: %s", n, e)
        if ds.available():
            log.info("%s: OK (%d examples)", n, len(ds.load()))
        else:
            failed.append(n)
    if failed:
        log.error("not available: %s", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
