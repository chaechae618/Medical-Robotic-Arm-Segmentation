# Journey: segmenting a robot arm

| Stage | Question | Outcome | Next decision |
|---|---|---|---|
| 1. Data (07-16 to 07-22) | Are the images and labels usable as they are? | Polygon .txt labels from 7 sessions and 3 views, merged into one binary mask per frame | Build pair matching that survives missing folders |
| 2. Model choice (07-22) | Which architecture fits one thin, articulated object? | SegFormer with a pretrained MiT encoder, size b2 | Read the SegFormer paper before training |
| 3. Augmentation (07-23) | How much augmentation does lighting and noise need? | Three levels defined, moderate chosen | Train with Dice in the loss |
| 4. Training (week of 07-23) | Does it converge on 9,132 pairs? | PA 99.78%, mean IoU 98.57%, mean Dice 99.28% at epoch 48 | Present at the 07-31 final |
| 5. Write-up (2026) | What do those numbers measure? | Random frame split across sessions; mean IoU includes background; metric cell missing | Restore metrics, report the arm alone, plan a session split |

## 1. Data

The raw material was RGB frames of the robot arm from seven capture sessions on 2025-05-26, each filmed from the left, right and top.
Labels came as polygon files, one polygon per visible part of the arm, all with class 0.
I merged the polygons of each frame into one PNG mask, 255 for arm and 0 for background.
The downstream use only asks "is this pixel the arm?", and one class keeps the labels consistent across views.
Pair matching walks every session and view folder.
It reports missing folders instead of failing, because two of the early folders had a different layout.
The 07-23 progress report counted 9,072 matched pairs.
The final run used 9,132 after the last folders were added.

## 2. Model choice

Bounding boxes were ruled out first, since an arm is mostly empty space inside its own box.
Among segmentation models, I picked SegFormer for three reasons.
Its hierarchical transformer encoder sees the whole frame, which helps when one link hides another.
Its all-MLP decoder is light.
Its ImageNet-pretrained encoder learns quickly from a single foreground class.
The script keeps b0, b2, b3 and b4 as options.
I trained b2 because the final system has to run beside a robot, and b2 is the documented middle ground between speed and accuracy.

## 3. Augmentation

The sessions differ in lighting and sensor noise more than in pose, so augmentation targets appearance.
I defined three levels:
1. Light: flip and brightness.
2. Moderate: rotations, shift-scale, colour jitter and Gaussian noise.
3. Heavy: adds blur, CLAHE, gamma and coarse dropout.

Heavy made the early epochs noisy for little visible gain, so the reported run uses moderate.
The loss is 0.7 cross-entropy plus 0.3 Dice, because the arm covers a small share of each frame.

## 4. Training

With 512 x 512 inputs, batch 8, AdamW at 1e-4 and a plateau scheduler, the model converged quickly.
At epoch 48 it reached pixel accuracy 99.78%, mean IoU 98.57% and mean Dice 99.28%.
The predicted masks were smoother than the polygon labels, so some of the remaining "error" is label noise.

## 5. Write-up

Writing this README, I asked what 98.57% actually measures, and found three things:
1. The validation split is a random draw of frames across all seven sessions, so most validation frames have a near-copy in training.
2. Mean IoU over two classes includes the background, which fills most of the frame.
3. The cell that defined the metric functions was never committed.

I restored the metrics in `model/metrics.py` with an arm-only report.
A synthetic frame with an arm covering 8% of the image and a 3-pixel overshoot on one edge reproduces the size of the gap: mean IoU 98.49% against arm-only IoU 97.22%.
The session folders already allow a leave-one-session-out split, which is the first item on the roadmap.
