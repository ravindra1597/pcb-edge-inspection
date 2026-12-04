"""
Build an UNSEEN-BOARD version of the PCB defect dataset.

Why: in the original split, every test image comes from a board that also
appears in train (and nearly every one from a source photo that also appears
in train), so the test score measures "known boards". Here whole boards are
held out, so the test set contains board designs the model has never seen.

What it does (read-only on the original data, writes a NEW folder):
  * Finds every unique crop (train folder holds each crop twice: a color
    copy and a grayscale copy; valid/test hold color only).
  * Picks held-out boards with a fixed random seed (not by hand):
        2 boards -> test,   1 board -> validation,   the rest -> train.
    Boards with fewer than --min-crops crops (board 12) always stay in train.
  * Train gets both color and grayscale copies of its crops (as before).
    Held-out boards use the COLOR copy only (the original, unaugmented image).
  * Copies images + YOLO labels, writes data.yaml and manifest.csv.

Usage (repo root):
    python scripts/make_board_split.py
    python scripts/make_board_split.py --test-boards 06,09 --val-board 11   # manual override
Output: data/pcb_boards/{train,valid,test}/{images,labels}, data.yaml, manifest.csv
"""
import argparse
import csv
import itertools
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
RF = re.compile(r"[._-](jpg|jpeg|png|bmp)\.rf\.[0-9a-fA-F]+$", re.I)
NAME = re.compile(r"^(?P<variant>.+?)_(?P<board>\d+)_(?P<defect>[a-z_]+?)_(?P<img>\d+)_(?P<crop>\d+)_(?P<size>\d+)$")


def base(p):
    return RF.sub("", p.stem)


def is_gray(path, tol=2, frac=0.99):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    ok = (np.abs(a[..., 0] - a[..., 1]) <= tol) & (np.abs(a[..., 1] - a[..., 2]) <= tol)
    return ok.mean() >= frac


def count_instances(label_path):
    c = Counter()
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            if line.strip():
                c[int(line.split()[0])] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pcb_defects")
    ap.add_argument("--out", default="data/pcb_boards")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-crops", type=int, default=50)
    ap.add_argument("--n-test", type=int, default=2)
    ap.add_argument("--test-boards", default="")
    ap.add_argument("--val-board", default="")
    ap.add_argument("--force", action="store_true", help="overwrite the output folder if it exists")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} already exists. Use --force to rebuild it.")
        shutil.rmtree(out)

    names = yaml.safe_load((data / "data.yaml").read_text())["names"]
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}

    # ---- collect files -------------------------------------------------
    recs = []  # dicts: path, label, origin, board, defect, base, gray
    bad = 0
    for origin in ("train", "valid", "test"):
        for p in sorted((data / origin / "images").glob("*")):
            if p.suffix.lower() not in IMG_EXT:
                continue
            m = NAME.match(base(p))
            if not m:
                bad += 1
                continue
            d = m.groupdict()
            recs.append(dict(path=p, label=data / origin / "labels" / f"{p.stem}.txt", origin=origin,
                             board=d["board"], defect=d["defect"], base=base(p), gray=is_gray(p)))
    if bad:
        raise SystemExit(f"{bad} file names could not be parsed - run audit_pairs.py first")
    missing = [r["path"].name for r in recs if not r["label"].exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images have no label file, e.g. {missing[:3]}")

    # unique crops = color copies only (every crop has exactly one color copy)
    color = [r for r in recs if not r["gray"]]
    crops_by_board = defaultdict(list)
    for r in color:
        crops_by_board[r["board"]].append(r)
    if len({r["base"] for r in color}) != len(color):
        raise SystemExit("some crops have more than one color copy - unexpected, stopping")

    print("=== Unique crops per board (color copies) ===")
    for b in sorted(crops_by_board):
        c = Counter(r["defect"] for r in crops_by_board[b])
        print(f"board {b}: {len(crops_by_board[b]):4d}  {dict(c)}")
    print(f"total unique crops: {len(color)}")

    # ---- choose held-out boards ---------------------------------------
    eligible = sorted(b for b in crops_by_board if len(crops_by_board[b]) >= args.min_crops)
    classes = set(names.values())

    def covers_all_defects(boards):
        return {r["defect"] for b in boards for r in crops_by_board[b]} >= classes

    if args.test_boards:
        test_boards = args.test_boards.split(",")
        val_board = args.val_board
        if not val_board:
            raise SystemExit("with --test-boards you must also give --val-board")
    else:
        rng = random.Random(args.seed)
        order = eligible[:]
        rng.shuffle(order)
        chosen = None
        for combo in itertools.permutations(order, args.n_test + 1):
            t, v = list(combo[: args.n_test]), combo[args.n_test]
            if covers_all_defects(t) and covers_all_defects([v]):
                chosen = (t, v)
                break
        if not chosen:
            raise SystemExit("no combination of boards covers all defect classes")
        test_boards, val_board = chosen
    test_boards = sorted(test_boards)
    print(f"\nHeld-out TEST boards: {test_boards}   VALIDATION board: {val_board}   (seed {args.seed})")

    # ---- assign ---------------------------------------------------------
    assign = []  # (split, rec)
    for r in recs:
        b = r["board"]
        if b in test_boards:
            if not r["gray"]:
                assign.append(("test", r))
        elif b == val_board:
            if not r["gray"]:
                assign.append(("valid", r))
        else:
            assign.append(("train", r))

    # ---- write ----------------------------------------------------------
    for s in ("train", "valid", "test"):
        (out / s / "images").mkdir(parents=True, exist_ok=True)
        (out / s / "labels").mkdir(parents=True, exist_ok=True)
    rows = []
    for s, r in assign:
        shutil.copy2(r["path"], out / s / "images" / r["path"].name)
        shutil.copy2(r["label"], out / s / "labels" / r["label"].name)
        rows.append([s, r["board"], r["defect"], r["path"].name, r["origin"], "gray" if r["gray"] else "color"])
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "board", "defect", "file", "original_split", "color_mode"])
        w.writerows(rows)
    cfg = {"path": str(out.resolve().as_posix()), "train": "train/images", "val": "valid/images",
           "test": "test/images", "nc": len(names), "names": {int(k): v for k, v in names.items()}}
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    # ---- summary + self checks ------------------------------------------
    print("\n=== New split ===")
    inst = {s: Counter() for s in ("train", "valid", "test")}
    for s, r in assign:
        inst[s].update(count_instances(r["label"]))
    for s in ("train", "valid", "test"):
        items = [r for ss, r in assign if ss == s]
        bs = sorted({r["board"] for r in items})
        gray = sum(r["gray"] for r in items)
        ci = {names[k]: v for k, v in sorted(inst[s].items())}
        print(f"{s:5s}: {len(items):4d} images ({gray} grayscale) | boards {bs}\n       labeled defect instances: {ci}")
    tr = {r["board"] for s, r in assign if s == "train"}
    ho = {r["board"] for s, r in assign if s != "train"}
    assert not (tr & ho), "a held-out board leaked into train"
    assert all(not r["gray"] for s, r in assign if s != "train"), "grayscale copy in held-out split"
    assert len({r["base"] for s, r in assign if s != "train"}) == sum(1 for s, r in assign if s != "train")
    print("\nChecks passed: no held-out board in train; held-out splits contain only original color crops.")
    print(f"Wrote {out}/  (data.yaml, manifest.csv). The original {data}/ was not changed.")


if __name__ == "__main__":
    main()
