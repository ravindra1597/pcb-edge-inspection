"""
Train/valid/test leakage audit for the PCB defect dataset.

Question answered: do images in the test (and valid) split come from the same
source photo, or the same board, as images in the training split?

Three checks, from weakest to strictest:
  1. Augmentation copies  - same base name once Roboflow's ".rf.<hash>" suffix
                            is removed (e.g. one source image exported twice).
  2. Same source image    - same name once a trailing crop suffix such as
                            "_2_600" is removed (crops of one board photo).
  3. Same board template  - same leading board id (e.g. "01" in
                            "01_missing_hole_01_2_600").
Plus a content check that does not rely on file names:
  4. Near-duplicate images - perceptual hash (dHash) distance <= --hash-dist.

Usage (from the repo root, on the machine that has the data):
    python scripts/audit_split.py
    python scripts/audit_split.py --data data/pcb_defects --csv audit_report.csv

Only needs Pillow and numpy. Read-only: it never modifies the dataset.
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train", "valid", "test")

RF_SUFFIX = re.compile(r"[._-](jpg|jpeg|png|bmp)\.rf\.[0-9a-fA-F]+$", re.I)
CROP_SUFFIX = re.compile(r"_\d+_\d+$")          # e.g. _2_600
BOARD_ID = re.compile(r"^(\d+)")                 # leading digits


def base_name(path: Path) -> str:
    """File name without extension and without Roboflow's _jpg.rf.<hash> tail."""
    return RF_SUFFIX.sub("", path.stem)


def source_key(path: Path) -> str:
    return CROP_SUFFIX.sub("", base_name(path))


def board_key(path: Path) -> str:
    m = BOARD_ID.match(base_name(path))
    return m.group(1) if m else ""


def dhash(path: Path, size: int = 8) -> int:
    with Image.open(path) as im:
        g = im.convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def load(data: Path):
    items = {}
    for split in SPLITS:
        folder = data / split / "images"
        files = sorted(p for p in folder.glob("*") if p.suffix.lower() in IMG_EXT) if folder.exists() else []
        items[split] = files
    return items


def overlap_report(name, key_fn, items):
    """Count how many test/valid images share a key with train (and test with valid)."""
    keys = {s: defaultdict(list) for s in SPLITS}
    for s, files in items.items():
        for p in files:
            keys[s][key_fn(p)].append(p)
    rows = []
    out = {}
    for target in ("test", "valid"):
        n = len(items[target])
        if n == 0:
            continue
        hit = [p for p in items[target] if key_fn(p) in keys["train"] and key_fn(p) != ""]
        out[target] = (len(hit), n)
        for p in hit:
            rows.append((name, target, p.name, key_fn(p), len(keys["train"][key_fn(p)])))
    if items["test"] and items["valid"]:
        hit = [p for p in items["test"] if key_fn(p) in keys["valid"] and key_fn(p) != ""]
        out["test~valid"] = (len(hit), len(items["test"]))
    distinct = {s: len(keys[s]) for s in SPLITS}
    return out, distinct, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pcb_defects")
    ap.add_argument("--csv", default="audit_report.csv")
    ap.add_argument("--hash-dist", type=int, default=4)
    ap.add_argument("--no-hash", action="store_true", help="skip the (slower) image-content check")
    args = ap.parse_args()

    data = Path(args.data)
    items = load(data)

    print("=== Dataset ===")
    for s in SPLITS:
        print(f"{s:6s}: {len(items[s])} images")
    if not items["train"] or not items["test"]:
        raise SystemExit("train/ or test/ images folder missing or empty - check --data")

    print("\n=== Example file names (check that the key parsing makes sense) ===")
    for s in SPLITS:
        for p in items[s][:3]:
            print(f"{s:6s} {p.name}\n       base={base_name(p)!r}  source={source_key(p)!r}  board={board_key(p)!r}")

    all_rows = []
    checks = [
        ("1. same base name (augmentation copies)", base_name),
        ("2. same source image (crops of one photo)", source_key),
        ("3. same board template", board_key),
    ]
    print("\n=== Name-based overlap with TRAIN ===")
    for title, fn in checks:
        out, distinct, rows = overlap_report(title, fn, items)
        all_rows += rows
        t = out.get("test", (0, len(items["test"])))
        v = out.get("valid", (0, len(items["valid"])))
        print(f"{title}")
        print(f"   test : {t[0]}/{t[1]} images ({100*t[0]/max(t[1],1):.0f}%) share a key with train")
        print(f"   valid: {v[0]}/{v[1]} images ({100*v[0]/max(v[1],1):.0f}%) share a key with train")
        if "test~valid" in out:
            tv = out["test~valid"]
            print(f"   test~valid: {tv[0]}/{tv[1]} test images share a key with valid")
        print(f"   distinct keys  train={distinct['train']}  valid={distinct['valid']}  test={distinct['test']}")

    if not args.no_hash:
        print("\n=== Content check: near-duplicate images (dHash) ===")
        train_h = [(p, dhash(p)) for p in items["train"]]
        near = 0
        for p in items["test"]:
            h = dhash(p)
            best = min(train_h, key=lambda x: hamming(h, x[1]))
            d = hamming(h, best[1])
            if d <= args.hash_dist:
                near += 1
                all_rows.append(("4. near-duplicate (dHash)", "test", p.name, best[0].name, d))
        n = len(items["test"])
        print(f"test images with a near-duplicate in train (distance <= {args.hash_dist}): {near}/{n} ({100*near/n:.0f}%)")
        print("Note: hashing finds copies and light edits, NOT different crops of the same board;")
        print("      the file-name checks above are the main test for crops.")

    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["check", "split", "image", "matched_key_or_image", "count_or_distance"])
        w.writerows(all_rows)
    print(f"\nDetails written to {args.csv}")


if __name__ == "__main__":
    main()
