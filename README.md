# Robot arm segmentation with SegFormer

Pixel-level segmentation of a collaborative robot arm in camera images taken from three viewpoints.
It uses SegFormer (MiT-b2 backbone) fine-tuned on **9,132 image-mask pairs** from seven capture sessions.
On the validation split it reached **pixel accuracy 99.78%, mean IoU 98.57% and mean Dice 99.28%** after 48 epochs.
The predicted masks also have smoother edges than the hand-drawn polygons they were trained on.

| | |
|---|---|
| Where | DGIST Intelligent Bio-OptoMechatronics (IBOM) Lab, 2025 graduate summer internship |
| When | July 2025 (data collected 2025-05-26, training in the week of 07-21) |
| My role | Mask generation from polygon labels, data pipeline, augmentation levels, model choice, training and evaluation |
| Sibling work | [Needle-insertion-force-prediction](https://github.com/chaechae618/Needle-insertion-force-prediction) and [Bio-image-classification](https://github.com/chaechae618/Bio-image-classification), from the same internship |

## Why this project

The lab's long-term target is a robot that assists with needle procedures such as epidural injections.
Before a robot can be trusted near a patient, a camera has to know exactly where the arm is in every frame.
That is needed for collision checks and to anchor the needle tip, which sits at the end of the arm.
Bounding boxes are too coarse for this, because an arm is a thin, articulated shape and most of its box is background.
So the task was pixel-level segmentation of one object.
The object has clear edges, but it is seen from the left, right and top under changing light and sensor noise.

## Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| SegFormer with a MiT-b2 backbone | U-Net or DeepLabV3 with a CNN encoder | Transformer attention sees the whole arm at once, which helps when one link hides another. The decoder is light, and the ImageNet-pretrained encoder learns fast from one object class |
| MiT-b2 | b0 (fastest) or b4 (most accurate) | The final system has to run next to a robot. b2 was the middle ground between speed and accuracy, and b3 and b4 are configured in the script for later comparison |
| Merge every polygon of a frame into one binary mask | Keep the polygons as separate parts | The downstream use needs "arm or not arm", not link identities. One class keeps the labels consistent across views |
| Loss of 0.7 cross-entropy + 0.3 Dice | Cross-entropy alone | The arm covers a small share of each frame. Dice keeps the foreground from being swamped by background pixels |
| Three augmentation levels; "moderate" used for training | One fixed recipe | Light (flip, brightness) underfits the lighting changes. Heavy (blur, dropout, CLAHE, noise) slows convergence. Moderate adds flips, rotation, shift-scale, colour jitter and Gaussian noise |
| 512 x 512 input, batch 8, AdamW 1e-4, plateau scheduler, early stopping after 10 flat epochs | A fixed 50-epoch run | Stops spending GPU time once validation loss flattens. The reported scores come from epoch 48 of the 50-epoch budget |
| Split 80/20 stratified by view | A random split ignoring the view | Each view keeps the same share in train and validation. See Evaluation for what this split does not guard against |

## How it works

```mermaid
flowchart LR
    A["RGB frame<br/>left / right / top"] --> C["resize 512, normalise,<br/>moderate augmentation"]
    B["polygon .txt labels"] --> D["one binary PNG mask<br/>255 arm, 0 background"]
    D --> C
    C --> E["SegFormer MiT-b2<br/>2 classes"]
    E --> F["upsample logits to 512"]
    F --> G["0.7 CE + 0.3 Dice"]
    F --> H["argmax mask"]
    H --> I["pixel accuracy, IoU, Dice"]
```

## Installation and usage

The images belong to the lab and are not in this repository.
The three code files are cells of one notebook.
Run them in this order, with the data roots set in `main()`:

```bash
pip install torch torchvision transformers albumentations opencv-python scikit-learn tqdm matplotlib
# 1. data/dataset_and_augmentation.py   pair matching, dataset, augmentation levels
# 2. model/loss.py                      0.7 CE + 0.3 Dice
# 3. model/metrics.py                   IoU, Dice, pixel accuracy (restored, see below)
# 4. model/train_segformer.py           model, training and validation loop, main()
python model/metrics.py                 # self-check of the metric functions, no data needed
```

## Evaluation

### What the model achieved

| Metric (validation split, epoch 48) | Value |
|---|---|
| Pixel accuracy | 99.78% |
| Mean IoU (arm and background) | 98.57% |
| Mean Dice | 99.28% |

The predictions in `results/` show clean silhouettes in all three views.
The masks also follow the true edge more smoothly than the polygon labels do.
In places, the "errors" the metric counts are label noise rather than model mistakes.

### What these numbers do not show

I re-read the training code for this README, and three points shape how far the numbers carry:

1. **The split is by frame, not by session.** The 9,132 pairs come from seven capture sessions (`Fr5_intertek_1st` to `7th`), and the split is a random 80/20 draw. Consecutive frames from one session are near-copies, so most validation frames have a close twin in training. The score is closer to "can it redraw frames like these" than to "does it work in a new session". A leave-one-session-out split is the honest test, and the session folders already make it possible.
2. **Mean IoU includes the background.** With two classes, the mean averages the arm with a background class that fills most of the frame and scores near 1. `model/metrics.py` restores the metric code (the original helper cell was never committed) and reports the arm on its own. A synthetic frame where the arm covers 8% of the image and the prediction overshoots one edge by 3 pixels illustrates the gap. It reaches pixel accuracy 99.77% and mean IoU 98.49%, very close to the real results, while the arm-only IoU is 97.22%.
3. **There is no speed measurement.** MiT-b2 was chosen partly for speed, but inference time per frame was never recorded.

### Limitations

- One robot model, one room and seven sessions captured on the same day.
- Validation was used both for early stopping and for reporting. There is no untouched test set.
- No comparison against a CNN baseline was run, so the claim that SegFormer is the better choice rests on the literature, not on this data.

## What came next

The 2025-07-31 internship presentation placed this model as the first stage of a procedure-assist pipeline.
First segment the arm, then follow the needle at its tip in the X-ray ([Bio-image-classification](https://github.com/chaechae618/Bio-image-classification)).
The optical force signal tells when the tip has passed through tissue ([Needle-insertion-force-prediction](https://github.com/chaechae618/Needle-insertion-force-prediction)).

Roadmap:
1. Leave-one-session-out evaluation with arm-only IoU and boundary F-score.
2. Measure frames per second for b0, b2 and b3 on the lab GPU, and pick the backbone from that curve.
3. Add frames with occlusion (hands, drapes) and other robots before claiming generalization.

## Repository layout

```
data/description.md                 image, polygon label and mask formats
data/dataset_and_augmentation.py    pair matching across sessions and views, dataset, augmentation
model/loss.py                       combined cross-entropy and Dice loss
model/metrics.py                    IoU, Dice, pixel accuracy, arm-only report (restored in 2026)
model/train_segformer.py            SegFormer wrapper, train and validation loops, main()
results/                            metric curves and example predictions
docs/JOURNEY.md                     how the task moved from data collection to results
```

## What I learned

A near-perfect score on one object usually says more about the split and the metric than about the model.
The useful work after seeing 98.57% was to ask which frames the model had effectively seen before, and which pixels make up the average.
