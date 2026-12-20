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
images, then evaluate it and present the results well enough to show in a portfolio.

Planned scope:
- Classes: `fish`, `coral` (more can be added later)
- Framework: [Ultralytics YOLO](https://docs.ultralytics.com/) in Python, starting from
  pretrained weights (transfer learning) rather than training from scratch
- Deliverables: a trained model, evaluation metrics and plots, example predictions, a
  clear README, and optionally a small demo (for example a Gradio or Streamlit app)

Still to decide: the dataset source, the YOLO version and model size, and where training
runs (local CPU or GPU, or Google Colab).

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
- Never commit datasets, `runs/`, or large weight files (`*.pt`). `.gitignore` doesn't
  cover these yet, so add them before the first data download.
- Platform: Windows. Use paths that work cross-platform (`pathlib`).
