"""Convert CoralscapesV2 (segmentation masks) into YOLO format (one .txt of boxes per image).

Dataset: https://huggingface.co/datasets/josauder/coralscapesV2 (Apache 2.0)
Output:  <out>/images/{train,val,test}/  and  <out>/labels/{train,val,test}/

Try a few images first (streams them, no full download):
    python src/prepare_data.py --limit 3
Full run (downloads about 6.9 GB into <raw>):
    python src/prepare_data.py
"""

import argparse
import io
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from PIL import Image
from scipy import ndimage

REPO = "josauder/coralscapesV2"
REVISION = "7adf51d7a4e9e62c0f8913977f17d5fc3a0e38a4"  # fixed version, so results can be repeated

CLASSES = ["fish", "coral_alive", "coral_bleached", "coral_dead"]  # position = YOLO class id
SPLITS = {"train": ("train", 9), "val": ("validation", 1), "test": ("test", 3)}  # name in dataset, number of files

FISH_LABEL = 25  # each fish has its own id: 25 * 2000 + index
IDS_PER_LABEL = 2000


def coral_class(name):
    """Return our class name for a dataset label, or None if it is not coral."""
    if name.startswith(("millepora", "algae covered")) or name == "dead giant clam":
        return None  # fire coral is not a true coral; algae-covered coral and clams are left out
    if name in ("cirrhipathes", "turbinaria"):
        return "coral_alive"  # these two labels do not state a condition: assumed alive
    return {"alive": "coral_alive", "bleached": "coral_bleached", "dead": "coral_dead"}.get(name.split()[-1])


def mask_to_boxes(label, instance_ids, coral_labels, min_coral):
    """Turn the masks of one image into a list of (class id, x0, y0, x1, y1) in pixels."""
    boxes = []

    # Fish: one box per fish id. Shift ids so fish start at 1 and everything else is 0.
    ids = instance_ids.astype(np.int32)
    first_id = FISH_LABEL * IDS_PER_LABEL
    fish = np.where(ids // IDS_PER_LABEL == FISH_LABEL, ids - first_id + 1, 0)
    for area in ndimage.find_objects(fish):
        if area is not None:
            y, x = area
            boxes.append((0, x.start, y.start, x.stop, y.stop))

    # Coral: no ids, so every connected patch of the same coral label becomes one box.
    min_pixels = min_coral * label.size
    for value in np.unique(label):
        if int(value) not in coral_labels:
            continue
        patches, _ = ndimage.label(label == value, structure=np.ones((3, 3)))
        pixels = np.bincount(patches.ravel())
        for number, (y, x) in enumerate(ndimage.find_objects(patches), start=1):
            if pixels[number] >= min_pixels:
                boxes.append((coral_labels[int(value)], x.start, y.start, x.stop, y.stop))
    return boxes


def convert_image(job):
    """Write one image and its label file. Return how many boxes of each class it has."""
    row, split, out, coral_labels, min_coral = job
    label = np.array(Image.open(io.BytesIO(row["label"]["bytes"])))
    instance_ids = np.array(Image.open(io.BytesIO(row["instance_ids"]["bytes"])))
    image = Image.open(io.BytesIO(row["image"]["bytes"]))
    height, width = label.shape
    if image.size != (width, height) or instance_ids.shape != label.shape:
        raise ValueError(f"{row['stem']}: image and mask sizes do not match")

    boxes = mask_to_boxes(label, instance_ids, coral_labels, min_coral)
    lines = [
        f"{c} {(x0 + x1) / 2 / width:.6f} {(y0 + y1) / 2 / height:.6f} "
        f"{(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}\n"
        for c, x0, y0, x1, y1 in boxes
    ]
    suffix = {"JPEG": ".jpg", "PNG": ".png"}[image.format]
    (out / "images" / split / f"{row['stem']}{suffix}").write_bytes(row["image"]["bytes"])
    (out / "labels" / split / f"{row['stem']}.txt").write_text("".join(lines))
    return Counter(CLASSES[b[0]] for b in boxes)


def read_rows(split, raw, limit):
    """Yield the images of one split, one at a time."""
    name, number_of_files = SPLITS[split]
    for i in range(number_of_files):
        path = f"instances/{name}-{i:05d}-of-{number_of_files:05d}.parquet"
        if limit:  # read only the start of the first file over the network
            with HfFileSystem().open(f"datasets/{REPO}@{REVISION}/{path}") as f:
                rows = pq.ParquetFile(f).iter_batches(batch_size=1)
                for _, batch in zip(range(limit), rows):
                    yield batch.to_pylist()[0]
            return
        local = hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION, local_dir=raw)
        for batch in pq.ParquetFile(local).iter_batches(batch_size=16):
            yield from batch.to_pylist()


def in_chunks(items, size):
    chunk = []
    for item in items:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def main():
    parser = argparse.ArgumentParser(description="Convert CoralscapesV2 to YOLO format")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"), help="where the download is stored")
    parser.add_argument("--out", type=Path, default=Path("data/processed"), help="where the YOLO files go")
    parser.add_argument("--splits", nargs="+", choices=list(SPLITS), default=list(SPLITS))
    parser.add_argument("--limit", type=int, default=0, help="images per split for a quick try (0 = all)")
    parser.add_argument("--min-coral", type=float, default=0.001,
                        help="ignore coral patches smaller than this share of the image")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    names_file = hf_hub_download(REPO, "id2label.json", repo_type="dataset", revision=REVISION)
    names = json.loads(Path(names_file).read_text(encoding="utf-8"))
    coral_labels = {int(k): CLASSES.index(coral_class(v)) for k, v in names.items() if coral_class(v)}

    summary = {"dataset": REPO, "revision": REVISION, "min_coral": args.min_coral,
               "limit": args.limit, "classes": CLASSES, "splits": {}}
    with ProcessPoolExecutor(args.workers) as pool:
        for split in args.splits:
            for kind in ("images", "labels"):
                (args.out / kind / split).mkdir(parents=True, exist_ok=True)
            images, boxes = 0, Counter()
            for rows in in_chunks(read_rows(split, args.raw, args.limit), 64):
                jobs = [(row, split, args.out, coral_labels, args.min_coral) for row in rows]
                for counts in pool.map(convert_image, jobs, chunksize=4):
                    images += 1
                    boxes.update(counts)
                print(f"{split}: {images} images done", flush=True)
            summary["splits"][split] = {"images": images, "boxes": {c: boxes[c] for c in CLASSES}}

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["splits"], indent=2))


if __name__ == "__main__":
    main()
