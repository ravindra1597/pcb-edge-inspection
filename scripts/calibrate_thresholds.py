"""
Calibrate the decision thresholds and check PASS evidence.

Protocol (so the test set is used once, not for tuning):
  1. Pick the thresholds on the VALID split only.
  2. Report the result of those thresholds on the TEST split.

Two kinds of samples:
  * positives : the labeled images (each contains at least one defect).
  * negatives : defect-free crops (300x300) cut from the same images where NO
                labeled box is nearby. Run at imgsz 224 so the board is shown to
                the model at about the same scale as a 600x600 image at imgsz 416.
                These are per-CROP samples, not whole boards.

What it decides (rules can be changed with the options):
  T_fail : smallest threshold where defect-free crops are falsely flagged at most
           --max-false-fail of the time AND detection precision on positives is at
           least --min-precision.
  T_unc  : smallest threshold where defect-free crops get any detection at most
           --max-unc-clean of the time.
It also reports the false-pass rate (defective image, nothing above T_unc), and
brightness/sharpness statistics so the frame-quality cutoffs can be checked.

Run from the repo root (laptop CPU is fine):
    python scripts/calibrate_thresholds.py --weights runs/detect/training_runs/yolov8n_pcb_baseline/weights/best.pt
Read-only on the dataset. Writes results/phase2/calibration/.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
GRID = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]


# ----------------------------------------------------------------- helpers
def load_gt(label_path, w, h):
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
                boxes.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def detect(model, img, imgsz, floor, device):
    r = model.predict(img, imgsz=imgsz, conf=floor, device=device, verbose=False)[0]
    xyxy = r.boxes.xyxy.cpu().numpy()
    conf = r.boxes.conf.cpu().numpy()
    cls = r.boxes.cls.cpu().numpy()
    return [dict(cls=int(c), conf=float(p), box=[float(v) for v in b]) for b, p, c in zip(xyxy, conf, cls)]


def mark_tp(dets, gts, iou_thr=0.5):
    for d in dets:
        d["tp"] = any(g[0] == d["cls"] and iou(d["box"], g[1:]) >= iou_thr for g in gts)
    return dets


def negative_windows(w, h, gts, size=300, stride=150, margin=20, min_std=10.0, gray=None):
    out = []
    for y in range(0, h - size + 1, stride):
        for x in range(0, w - size + 1, stride):
            win = (x, y, x + size, y + size)
            clear = all(
                g[3] + margin < win[0] or g[1] - margin > win[2] or g[4] + margin < win[1] or g[2] - margin > win[3]
                for g in gts
            )
            if clear and (gray is None or gray[y:y + size, x:x + size].std() >= min_std):
                out.append(win)
    return out


def collect(model, data_dir, split, args, rng):
    pos, neg, crops = [], [], []
    files = sorted(p for p in (data_dir / split / "images").glob("*") if p.suffix.lower() in IMG_EXT)
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_gt(data_dir / split / "labels" / f"{p.stem}.txt", w, h)
        dets = mark_tp(detect(model, img, args.imgsz, args.floor, args.device), gts)
        pos.append(dict(file=p.name, dets=dets, n_gt=len(gts), image=img))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for win in negative_windows(w, h, gts, args.crop, args.crop // 2, args.margin, args.min_std, gray):
            crops.append((p.name, img[win[1]:win[3], win[0]:win[2]]))
    rng.shuffle(crops)
    crops = crops[: args.max_neg]
    for name, crop in crops:
        neg.append(dict(file=name, dets=detect(model, crop, args.neg_imgsz, args.floor, args.device), image=crop))
    return pos, neg


def table(pos, neg):
    rows = []
    n_pos, n_neg = len(pos), len(neg)
    for t in GRID:
        pos_hit = sum(any(d["conf"] >= t and d["tp"] for d in s["dets"]) for s in pos)
        pos_any = sum(any(d["conf"] >= t for d in s["dets"]) for s in pos)
        tp = sum(d["tp"] for s in pos for d in s["dets"] if d["conf"] >= t)
        allp = sum(1 for s in pos for d in s["dets"] if d["conf"] >= t)
        neg_alarm = sum(any(d["conf"] >= t for d in s["dets"]) for s in neg)
        rows.append(dict(
            T=t,
            image_recall=pos_hit / n_pos if n_pos else float("nan"),
            false_pass=1 - pos_any / n_pos if n_pos else float("nan"),
            det_precision=tp / allp if allp else float("nan"),
            neg_alarm=neg_alarm / n_neg if n_neg else float("nan"),
        ))
    return rows


def choose(rows, args):
    t_fail = next((r["T"] for r in rows if r["neg_alarm"] <= args.max_false_fail
                   and (r["det_precision"] >= args.min_precision)), None)
    t_unc = next((r["T"] for r in rows if r["neg_alarm"] <= args.max_unc_clean), None)
    notes = []
    if t_fail is None:
        t_fail = rows[-1]["T"]
        notes.append("no threshold met the FAIL policy; using the highest grid value")
    if t_unc is None:
        t_unc = t_fail
        notes.append("no threshold met the clean-crop policy for UNCERTAIN; using T_fail")
    if t_unc > t_fail:
        t_unc = t_fail
        notes.append("T_unc was above T_fail; set equal (no UNCERTAIN band)")
    return t_fail, t_unc, notes


def evaluate(pos, neg, t_fail, t_unc):
    def top(s):
        return max((d["conf"] for d in s["dets"]), default=0.0)

    n_pos, n_neg = len(pos), len(neg)
    fail_pos = sum(top(s) >= t_fail for s in pos)
    correct_fail = sum(any(d["tp"] and d["conf"] >= t_fail for d in s["dets"]) for s in pos)
    unc_pos = sum(t_unc <= top(s) < t_fail for s in pos)
    pass_pos = sum(top(s) < t_unc for s in pos)
    fail_neg = sum(top(s) >= t_fail for s in neg)
    unc_neg = sum(t_unc <= top(s) < t_fail for s in neg)
    pass_neg = sum(top(s) < t_unc for s in neg)
    return {
        "positives": n_pos, "negatives": n_neg,
        "defective_images_FAIL": fail_pos / n_pos, "defective_images_FAIL_with_matching_defect": correct_fail / n_pos,
        "defective_images_UNCERTAIN": unc_pos / n_pos, "defective_images_PASS (false pass)": pass_pos / n_pos,
        "clean_crops_FAIL (false alarm)": fail_neg / n_neg if n_neg else None,
        "clean_crops_UNCERTAIN": unc_neg / n_neg if n_neg else None,
        "clean_crops_PASS": pass_neg / n_neg if n_neg else None,
    }


def quality_report(images):
    from quality import assess_frame_quality

    def stats(imgs):
        b = [assess_frame_quality(i)["brightness"] for i in imgs]
        s = [assess_frame_quality(i)["sharpness"] for i in imgs]
        f = [not assess_frame_quality(i)["ok"] for i in imgs]
        return b, s, float(np.mean(f))

    b, s, flagged = stats(images)
    out = {
        "n": len(images),
        "brightness_p1_p50_p99": [float(x) for x in np.percentile(b, [1, 50, 99])],
        "sharpness_p1_p5_p50": [float(x) for x in np.percentile(s, [1, 5, 50])],
        "flagged_by_default_cutoffs": flagged,
    }
    degraded = {
        "darkened (x0.15)": lambda i: np.clip(i.astype(np.float32) * 0.15, 0, 255).astype(np.uint8),
        "washed out (+150)": lambda i: np.clip(i.astype(np.int16) + 150, 0, 255).astype(np.uint8),
        "blur sigma 3": lambda i: cv2.GaussianBlur(i, (0, 0), 3),
        "blur sigma 6": lambda i: cv2.GaussianBlur(i, (0, 0), 6),
    }
    out["degraded"] = {}
    for name, fn in degraded.items():
        db, ds, fl = stats([fn(i) for i in images[:60]])
        out["degraded"][name] = {"sharpness_median": float(np.median(ds)), "brightness_median": float(np.median(db)),
                                 "flagged_by_default_cutoffs": fl}
    return out


def fmt(x):
    return "  n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:5.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-dir", default="data/pcb_defects")
    ap.add_argument("--out-dir", default="results/phase2/calibration")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--neg-imgsz", type=int, default=224)
    ap.add_argument("--floor", type=float, default=0.05, help="lowest detector confidence kept")
    ap.add_argument("--crop", type=int, default=300)
    ap.add_argument("--margin", type=int, default=20)
    ap.add_argument("--min-std", type=float, default=10.0, help="skip blank crops (grayscale std below this)")
    ap.add_argument("--max-neg", type=int, default=400, help="max defect-free crops per split")
    ap.add_argument("--max-false-fail", type=float, default=0.02)
    ap.add_argument("--min-precision", type=float, default=0.95)
    ap.add_argument("--max-unc-clean", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--t-fail", type=float, default=None, help="override the chosen FAIL threshold")
    ap.add_argument("--t-unc", type=float, default=None, help="override the chosen UNCERTAIN threshold")
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. --tag plateau")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    print("running the detector on VALID images and defect-free crops ...")
    v_pos, v_neg = collect(model, data_dir, "valid", args, rng)
    print(f"valid: {len(v_pos)} defective images, {len(v_neg)} defect-free crops")

    rows = table(v_pos, v_neg)
    print("\n=== VALID: threshold table ===")
    print(" T     image_recall  false_pass  det_precision  clean_crop_alarm")
    for r in rows:
        print(f"{r['T']:.2f}     {fmt(r['image_recall'])}        {fmt(r['false_pass'])}       {fmt(r['det_precision'])}          {fmt(r['neg_alarm'])}")

    t_fail, t_unc, notes = choose(rows, args)
    if args.t_fail is not None or args.t_unc is not None:
        notes.append(f"rule chose T_fail={t_fail:.2f}, T_uncertain={t_unc:.2f}; overridden by hand")
        t_fail = args.t_fail if args.t_fail is not None else t_fail
        t_unc = args.t_unc if args.t_unc is not None else t_unc
        if t_unc > t_fail:
            raise SystemExit("T_uncertain must not be above T_fail")
    print(f"\nChosen on VALID  ->  T_fail = {t_fail:.2f}   T_uncertain = {t_unc:.2f}   (detector floor should be <= {min(t_unc, 0.25):.2f})")
    for n in notes:
        print("NOTE:", n)

    print("\nrunning the detector on TEST images and defect-free crops (used once) ...")
    t_pos, t_neg = collect(model, data_dir, "test", args, rng)
    res_valid = evaluate(v_pos, v_neg, t_fail, t_unc)
    res_test = evaluate(t_pos, t_neg, t_fail, t_unc)
    print(f"\n=== Chosen thresholds applied ===   {'metric':45s} {'valid':>7s} {'test':>7s}")
    for k in res_test:
        a, b = res_valid[k], res_test[k]
        print(f"{'':32s}{k:45s} {fmt(a) if isinstance(a, float) else a!s:>7s} {fmt(b) if isinstance(b, float) else b!s:>7s}")

    qrep = quality_report([s["image"] for s in v_pos])
    print("\n=== Frame-quality statistics on VALID images (cutoffs now: brightness 35-225, sharpness >= 15) ===")
    print(f"brightness p1/p50/p99: {[round(x, 1) for x in qrep['brightness_p1_p50_p99']]}")
    print(f"sharpness  p1/p5/p50 : {[round(x, 1) for x in qrep['sharpness_p1_p5_p50']]}")
    print(f"dataset images flagged by the default cutoffs: {qrep['flagged_by_default_cutoffs']:.1%}")
    for name, v in qrep["degraded"].items():
        print(f"  {name:18s} brightness {v['brightness_median']:6.1f}  sharpness {v['sharpness_median']:7.1f}  flagged {v['flagged_by_default_cutoffs']:.0%}")

    # sample of the defect-free crops, so a human can check they look defect-free
    tiles = [cv2.resize(s["image"], (150, 150)) for s in t_neg[:20]]
    if tiles:
        while len(tiles) % 5:
            tiles.append(np.full((150, 150, 3), 255, np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)])
        cv2.imwrite(str(out_dir / "defect_free_crops_sample.png"), grid)

    summary = {
        "weights": args.weights, "T_fail": t_fail, "T_uncertain": t_unc, "notes": notes,
        "policy": {"max_false_fail": args.max_false_fail, "min_precision": args.min_precision, "max_unc_clean": args.max_unc_clean},
        "valid_table": rows, "valid_result": res_valid, "test_result": res_test, "quality": qrep,
        "negatives": {"crop": args.crop, "imgsz": args.neg_imgsz, "margin": args.margin, "min_std": args.min_std},
    }
    fname = f"calibration_summary{'_' + args.tag if args.tag else ''}.json"
    (out_dir / fname).write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_dir}/{fname} and defect_free_crops_sample.png")


if __name__ == "__main__":
    main()
