"""
Evaluate several model files (e.g. PyTorch FP32, TensorRT FP16, TensorRT FP32)
on the TEST split of one dataset, with the same settings, and write a summary.

Example (on the Jetson, inside the container):
  python3 scripts/eval_precision.py --dataset-dir data/pcb_defects \
      --model pytorch_fp32=/models_src/best.pt \
      --model trt_fp16=/models_src/best.engine \
      --model trt_fp32=/fp32/best.engine \
      --out-dir results/phase2/precision

Notes
- batch size is 1 so the timing is per image, like the deployed service.
- Ultralytics reports speed as milliseconds per image for preprocess, inference
  and postprocess inside its validator. This is NOT the same as the end-to-end
  API latency measured elsewhere in the README.
- A TensorRT engine is built for one input size and batch size. Use the same
  --imgsz that the engines were exported with (416).
"""
import argparse
import json
from pathlib import Path

import yaml


def write_local_yaml(dataset_dir: Path) -> Path:
    src = yaml.safe_load((dataset_dir / "data.yaml").read_text())
    names = src["names"]
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    cfg = {
        "path": str(dataset_dir.resolve().as_posix()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": {int(k): v for k, v in names.items()},
    }
    out = dataset_dir / "data_local.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def evaluate_one(label, path, data_yaml, args, scratch):
    from ultralytics import YOLO

    model = YOLO(str(path))
    m = model.val(
        data=str(data_yaml), split="test", imgsz=args.imgsz, batch=1,
        device=args.device, workers=args.workers, plots=False, verbose=False,
        project=str(scratch), name=label, exist_ok=True,
    )
    result = {
        "label": label,
        "model": str(path),
        "mAP50": float(m.box.map50),
        "mAP50-95": float(m.box.map),
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "speed_ms_per_image": {k: round(float(v), 3) for k, v in m.speed.items()},
        "per_class": {},
    }
    try:
        for i, c in enumerate(m.box.ap_class_index):
            p, r, ap50, ap = m.box.class_result(i)
            result["per_class"][m.names[int(c)]] = {
                "precision": float(p), "recall": float(r),
                "mAP50": float(ap50), "mAP50-95": float(ap),
            }
    except Exception as e:  # noqa: BLE001
        result["per_class_error"] = repr(e)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--model", action="append", required=True, metavar="LABEL=PATH",
                    help="repeat for each model, e.g. trt_fp16=/models_src/best.engine")
    ap.add_argument("--out-dir", default="results/phase2/precision")
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    n_test = len(list((dataset_dir / "test" / "images").glob("*")))
    if n_test == 0:
        raise SystemExit(f"no test images in {dataset_dir / 'test' / 'images'}")

    specs = []
    for item in args.model:
        if "=" not in item:
            raise SystemExit(f"--model must look like LABEL=PATH, got: {item}")
        label, path = item.split("=", 1)
        if not Path(path).exists():
            raise SystemExit(f"model file not found: {path}")
        specs.append((label, Path(path)))

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "_val_scratch"
    data_yaml = write_local_yaml(dataset_dir)
    print(f"test images: {n_test}   imgsz: {args.imgsz}   batch: 1   device: {args.device}")

    results = []
    for label, path in specs:
        print(f"\n=== {label}: {path} ===")
        results.append(evaluate_one(label, path, data_yaml, args, scratch))

    summary = {"dataset": str(dataset_dir), "test_images": n_test,
               "imgsz": args.imgsz, "batch": 1, "results": results}
    (out_dir / "precision_comparison.json").write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 86)
    print(f"{'model':<14}{'mAP50':>8}{'mAP50-95':>10}{'P':>8}{'R':>8}{'pre ms':>9}{'inf ms':>9}{'post ms':>9}")
    for r in results:
        s = r["speed_ms_per_image"]
        print(f"{r['label']:<14}{r['mAP50']:>8.4f}{r['mAP50-95']:>10.4f}{r['precision']:>8.4f}"
              f"{r['recall']:>8.4f}{s.get('preprocess', 0):>9.2f}{s.get('inference', 0):>9.2f}{s.get('postprocess', 0):>9.2f}")
    print(f"\nwritten: {out_dir / 'precision_comparison.json'}")


if __name__ == "__main__":
    main()
