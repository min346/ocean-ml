# CLAUDE.md

Guidance for Claude Code when working in this repository.

## About the user

The owner is a data science student who is building this as a **portfolio project** and is
**learning Claude Code** at the same time. Learning matters as much as the finished result.

## How to work with me (most important)

1. **Explain before you code.** Before writing or changing any code, say in plain language:
   - what the step is and why it's needed
   - which files you'll create or change
   - any new library, concept or command it uses (one or two sentences each)

   Then **wait for my go-ahead** before writing the code.
2. **Work in small steps.** One idea per step (for example "write the dataset config", not
   "build the whole training pipeline"). That keeps each change easy to review.
3. **Recap after each step.** Say what changed, how to run or check it, and what the
   output should look like.
4. **Teach the ML reasoning.** When a choice matters (model size, image size, epochs,
   augmentation, train/val split, metrics like mAP50 and mAP50-95), explain the trade-off
   and recommend one option.
5. **Don't hide errors.** If something fails, show the error, explain what it means, and
   propose a fix. Don't quietly work around it.
6. **Ask before** installing packages, downloading large datasets or model weights,
   committing, or pushing.

## Project goal

Train a **YOLO object detection model** that finds **fish** and **coral** in underwater
images and says whether each coral is alive, bleached or dead, then evaluate it and present
the results well enough to show in a portfolio.

Planned scope:
- Classes (YOLO ids 0 to 3): `fish`, `coral_alive`, `coral_bleached`, `coral_dead`.
  `coral_bleached` is rare, so always check its score separately
- Dataset: [CoralscapesV2](https://huggingface.co/datasets/josauder/coralscapesV2)
  (Apache 2.0, credit it in the README), using its official train/val/test split.
  site30 appears in both train and val; we chose to keep the split and note this in the README
- Framework: [Ultralytics YOLO](https://docs.ultralytics.com/) in Python, starting from
  pretrained weights (transfer learning) rather than training from scratch
- Deliverables: a trained model, evaluation metrics and plots, example predictions, a
  clear README, and optionally a small demo (for example a Gradio or Streamlit app)

Current setup: `src/train.py` starts from `yolo11n.pt` at image size 1280 by default (large,
because the fish are tiny). Training runs on a separate GPU machine, not on the laptop.

## Experiment plan: box vs mask

Compare a box model (YOLO detection) with a mask model (YOLO-seg) using four runs:

|                      | Baseline | Best recipe |
|----------------------|----------|-------------|
| **Box** (YOLO)       | Run 1    | Run 2       |
| **Mask** (YOLO-seg)  | Run 3    | Run 4       |

Order:
1. Train Run 1 and Run 3 with nothing extra added, then compare them. This is already a
   complete, fair result.
2. Try oversampling alone, then tiling alone, then both together. Keep whatever scores
   best as the "best recipe". Oversampling goes first because it is simpler.
3. Train Run 2 and Run 4 with that same recipe, then compare them.

Rules that keep the comparison fair:
- Box and mask runs being compared use the same images, split, model size, image size,
  epochs, seed and recipe. The only difference is box vs mask.
- Choose the best recipe on the **validation** set. Use the **test** set once, at the end.
- Compare both on **box mAP** (YOLO-seg outputs boxes too). Never compare mask mAP with
  box mAP; report mask mAP separately.
- Report each class separately as well as the overall score.
- If neither oversampling nor tiling helps, say so and keep the baseline as the final result.

## Planned folder structure

```
ocean-ml/
├── CLAUDE.md              # this file
├── README.md              # portfolio-facing project write-up
├── requirements.txt       # Python dependencies
├── configs/
│   └── data.yaml          # YOLO dataset config: paths + class names
├── data/                  # NOT committed to git (too large)
│   ├── raw/               # original downloaded dataset
│   └── processed/         # YOLO format
│       ├── images/{train,val,test}/
│       └── labels/{train,val,test}/   # one .txt per image: class x_center y_center w h (normalized)
├── notebooks/
│   ├── 01_explore_data.ipynb   # EDA: class balance, box sizes, sample images
│   └── 02_results.ipynb        # look at metrics and predictions
├── src/
│   ├── prepare_data.py    # convert/split raw data into YOLO format
│   ├── train.py           # train the model
│   ├── evaluate.py        # run validation/test metrics
│   └── predict.py         # run inference on new images
├── models/                # final chosen weights (large files not committed)
├── runs/                  # Ultralytics training output (NOT committed)
└── results/               # curated figures and example predictions for the README
```

This is the *planned* layout. Create folders only when a step needs them.

## Conventions

- Python 3.10+; put dependencies in `requirements.txt`.
- Scripts in `src/` should run from the repo root, for example `python src/train.py`.
- Keep settings such as paths, epochs and image size in configs or command-line
  arguments, not hard-coded.
- Set random seeds so results can be reproduced.
- Never commit datasets, `runs/`, or large weight files (`*.pt`). `.gitignore`
  already covers them.
- Platform: Windows. Use paths that work cross-platform (`pathlib`).
