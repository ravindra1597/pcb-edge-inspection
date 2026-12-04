"""
Leakage audit, part 2: parse the real file names, show what is shared between
splits, check whether the image-hash check is meaningful, and save a picture of
test images next to their same-source training images.

Run from the repo root:   python scripts/audit_pairs.py
Read-only. Writes audit_pairs.png (a montage) in the current folder.
"""
import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
RF = re.compile(r"[._-](jpg|jpeg|png|bmp)\.rf\.[0-9a-fA-F]+$", re.I)
NAME = re.compile(
    r"^(?P<variant>.+?)_(?P<board>\d+)_(?P<defect>[a-z_]+?)_(?P<img>\d+)_(?P<crop>\d+)_(?P<size>\d+)$"
)


def base(p):
    return RF.sub("", p.stem)


def parse(p):
    m = NAME.match(base(p))
    return m.groupdict() if m else None


def dhash(path, n=16):
    with Image.open(path) as im:
        g = im.convert("L").resize((n + 1, n), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pcb_defects")
    ap.add_argument("--rows", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    data = Path(args.data)

    files = {}
    for s in ("train", "valid", "test"):
        files[s] = sorted(p for p in (data / s / "images").glob("*") if p.suffix.lower() in IMG_EXT)

    parsed = {s: [(p, parse(p)) for p in files[s]] for s in files}
    bad = [(s, p.name) for s in files for p, d in parsed[s] if d is None]
    print(f"Unparsed file names: {len(bad)}")
    for s, n in bad[:5]:
        print("   ", s, n)

    print("\n=== What the names contain ===")
    for s in files:
        ds = [d for _, d in parsed[s] if d]
        print(f"{s:6s} variants={dict(Counter(d['variant'] for d in ds))}")
        print(f"       boards={dict(sorted(Counter(d['board'] for d in ds).items()))}")
        print(f"       defects={dict(Counter(d['defect'] for d in ds))}")
        print(f"       crop sizes={dict(Counter(d['size'] for d in ds))}  crop ids={dict(sorted(Counter(d['crop'] for d in ds).items()))}")

    def src(d): return (d["variant"], d["board"], d["defect"], d["img"])
    def brd(d): return (d["variant"], d["board"])

    keys = {s: defaultdict(list) for s in files}
    boards = {s: set() for s in files}
    for s in files:
        for p, d in parsed[s]:
            if d:
                keys[s][src(d)].append(p)
                boards[s].add(brd(d))

    print("\n=== Overlap with train, using parsed keys ===")
    for t in ("valid", "test"):
        n = sum(1 for _, d in parsed[t] if d)
        hit = sum(1 for _, d in parsed[t] if d and src(d) in keys["train"])
        bh = sum(1 for _, d in parsed[t] if d and brd(d) in boards["train"])
        print(f"{t:5s}: same SOURCE photo as a train image: {hit}/{n}   same BOARD(+variant) as a train image: {bh}/{n}")
    print(f"distinct boards  train={len(boards['train'])}  valid={len(boards['valid'])}  test={len(boards['test'])}")
    print(f"test boards never seen in train: {len(boards['test'] - boards['train'])}")

    print("\n=== Is the image-hash check meaningful? (16x16 dHash, 256 bits) ===")
    train_h = [(p, dhash(p)) for p in files["train"]]
    same, other = [], []
    for p, d in parsed["test"]:
        if not d:
            continue
        h = dhash(p)
        k = src(d)
        ds = [(int((h != th).sum()), tp) for tp, th in train_h]
        sib = [x for x, tp in ds if (parse(tp) and src(parse(tp)) == k)]
        non = [x for x, tp in ds if not (parse(tp) and src(parse(tp)) == k)]
        if sib:
            same.append(min(sib))
        if non:
            other.append(min(non))
    if same and other:
        print(f"closest train image of the SAME source:      median distance {np.median(same):.0f}  (min {min(same)}, max {max(same)})")
        print(f"closest train image of a DIFFERENT source:   median distance {np.median(other):.0f}  (min {min(other)}, max {max(other)})")
        print("If these two medians are close, the hash cannot tell sources apart and the earlier 100% result means nothing.")

    # montage
    random.seed(args.seed)
    cands = [(p, d) for p, d in parsed["test"] if d and src(d) in keys["train"]]
    picks = random.sample(cands, min(args.rows, len(cands)))
    cell = 260
    cols = 4
    W, H = cell * cols, (cell + 18) * len(picks)
    canvas = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(canvas)
    for r, (p, d) in enumerate(picks):
        sibs, seen = [], set()
        for q in keys["train"][src(d)]:
            if base(q) not in seen:
                seen.add(base(q))
                sibs.append(q)
        row = [("TEST", p)] + [("TRAIN", q) for q in sibs[: cols - 1]]
        for c, (tag, q) in enumerate(row):
            with Image.open(q) as im:
                im = im.convert("RGB")
                im.thumbnail((cell, cell))
                canvas.paste(im, (c * cell, r * (cell + 18) + 18))
            dr.text((c * cell + 2, r * (cell + 18) + 3), f"{tag} {base(q)[-22:]}", fill="black")
    canvas.save("audit_pairs.png")
    print("\nSaved audit_pairs.png: each row = one TEST image (left) and crops of the same source photo from TRAIN.")


if __name__ == "__main__":
    main()
