"""
Train YOLOv8n on a dataset folder, then evaluate best.pt on that folder's test split.

Same recipe as scripts/train.py (30 epochs, 416, seed 42); only the dataset and
the device/batch settings change, so experiments are comparable.

The dataset folder must contain train/, valid/, test/ (each with images/ and
labels/) and a data.yaml that has a `names` entry. The script writes its own
data_local.yaml with paths for THIS machine, so the same dataset folder works on
the laptop and on the Jetson.

Examples
  Laptop (CPU):
    python scripts/train_experiment.py --dataset-dir data/pcb_boards --name unseen_boards --device cpu --batch 8 --workers 0
  Jetson (GPU, inside the container):
    python3 scripts/train_experiment.py --dataset-dir data/pcb_boards --name gpu_unseen_boards --device 0 --batch 16 --workers 2
  Evaluate existing weights only:
    python3 scripts/train_experiment.py --dataset-dir data/pcb_boards --name eval_x --weights path/to/best.pt
"""
import argparse
import json
import time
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


def evaluate(weights, data_yaml, args, out_dir):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    m = model.val(
        data=str(data_yaml), split="test", imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=args.workers, plots=True,
        project=str(out_dir.parent), name=out_dir.name + "_test", exist_ok=True,
    )
    result = {
        "weights": str(weights),
        "split": "test",
        "mAP50": float(m.box.map50),
        "mAP50-95": float(m.box.map),
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "per_class": {},
    }
    try:  # per-class numbers; never let this break the run
        for i, c in enumerate(m.box.ap_class_index):
            p, r, ap50, ap = m.box.class_result(i)
            result["per_class"][m.names[int(c)]] = {
                "precision": float(p), "recall": float(r), "mAP50": float(ap50), "mAP50-95": float(ap)
            }
    except Exception as e:  # noqa: BLE001
        result["per_class_error"] = repr(e)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="0", help="'cpu' or a GPU index such as 0")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--project", default="training_runs")
    ap.add_argument("--weights", default="", help="skip training and just evaluate these weights")
    ap.add_argument("--pretrained", default="yolov8n.pt")
    ap.add_argument("--dry-run", action="store_true", help="write data_local.yaml and print the plan only")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    data_yaml = write_local_yaml(dataset_dir)
    n = {s: len(list((dataset_dir / s / "images").glob("*"))) for s in ("train", "valid", "test")}
    print(f"dataset {dataset_dir}: {n}   yaml: {data_yaml}")
    if args.dry_run:
        print(data_yaml.read_text())
        return

    out_dir = Path(args.project) / args.name
    if args.weights:
        weights = Path(args.weights)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        from ultralytics import YOLO

        t0 = time.time()
        YOLO(args.pretrained).train(
            data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=args.device, workers=args.workers, seed=args.seed, deterministic=True,
            project=args.project, name=args.name, exist_ok=True, val=True, plots=True,
        )
        print(f"\ntraining time: {(time.time() - t0) / 60:.1f} min")
        weights = out_dir / "weights" / "best.pt"

    result = evaluate(weights, data_yaml, args, out_dir)
    result["dataset"] = str(dataset_dir)
    result["test_images"] = n["test"]
    (out_dir / "test_metrics.json").write_text(json.dumps(result, indent=2))

    print(f"\n=== TEST RESULTS ({args.name}, {n['test']} test images) ===")
    print(f"mAP@0.50:      {result['mAP50']:.4f}")
    print(f"mAP@0.50:0.95: {result['mAP50-95']:.4f}")
    print(f"Precision:     {result['precision']:.4f}")
    print(f"Recall:        {result['recall']:.4f}")
    for k, v in result["per_class"].items():
        print(f"  {k:13s} P={v['precision']:.3f} R={v['recall']:.3f} mAP50={v['mAP50']:.3f} mAP50-95={v['mAP50-95']:.3f}")
    print(f"Saved {out_dir / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
