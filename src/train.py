"""Train a YOLO model on the fish and coral dataset, starting from pretrained weights.

    python src/train.py --name baseline
Quick try (5% of the images, 1 epoch):
    python src/train.py --name smoke --epochs 1 --fraction 0.05
"""

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train YOLO on fish and coral")
    parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--model", default="yolo11n.pt", help="pretrained weights to start from")
    parser.add_argument("--imgsz", type=int, default=1280, help="long side of the image; big, because fish are tiny")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=15, help="stop early after this many epochs without progress")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--fraction", type=float, default=1.0, help="share of the training images to use")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", required=True, help="results go to runs/<name>")
    args = parser.parse_args()

    # Ultralytics looks for relative dataset paths in its own folder, so give it the full path.
    config = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    config["path"] = str(Path(config["path"]).resolve())
    runs = Path("runs").resolve()
    runs.mkdir(exist_ok=True)
    data_file = runs / f"{args.name}_data.yaml"
    data_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    model = YOLO(args.model)
    model.train(
        data=str(data_file), imgsz=args.imgsz, epochs=args.epochs, patience=args.patience,
        batch=args.batch, fraction=args.fraction, workers=args.workers, seed=args.seed,
        project=str(runs), name=args.name,
    )


if __name__ == "__main__":
    main()
