# Pre-registration: P8 ego + road model (MSV-1)

Written before the test set is opened. No model has been run on the test frames and none of them has been
used for a choice. The commit that adds this file is the record of what was fixed.

## Test set

- 197 hand-labelled METEOR frames (140 day, 50 night, 7 dusk) from 193 clips, none used for training or validation.
  The plan says 200: dusk ended 3 frames short.
- SHA-256 of every file: `results/p5_lockbox.json`. The scorer stops if one differs.
- One labeller. Self-agreement on 30 frames (IoU): road 0.918, ego 0.767. An ego IoU near 0.77 is therefore about as
  high as these labels can measure.

## Models and thresholds

| Name | What it is | Road threshold | Ego threshold |
| --- | --- | --- | --- |
| **A (main model)** | PIDNet-S on our automatic labels, no human road or lane label | 0.93 | 0.20 |
| **C (second variant)** | As A, but undecided road labels filled by a classifier on DINOv2 features | 0.59 | 0.25 |
| IDD supervised (reference) | PIDNet-S on human IDD road labels | 0.19 | - |
| Cityscapes transfer (reference) | The PIDNet authors' Cityscapes weights | 0.45 | - |

- Every threshold is the one with the best IoU on the 50 validation frames, by the same rule for all models. Weight
  hashes and thresholds are in `configs/gates.yaml` (`p8_test`).
- **A is the main model because of a rule fixed before C was trained:** C had to gain at least 1 road IoU point (it gained
  2.1) and lose at most 1 ego point (it lost 1.8). It failed the second part. **The test scores will not change which
  model is the main one.**

## What is measured

- **Main numbers:** IoU of A for road and for ego lane at the thresholds above, pooled over the scored pixels of all
  frames (not on road users, the bonnet, the cropped bottom rows or outside the source image).
- Also: precision, recall, day / night / dusk rows, every model at threshold 0.5, and the collapse check (ego area ratio
  at most 2.0, less than 1% of the pixels above the horizon positive).
- **Intervals:** 95%, bootstrap over frames, 10,000 draws; paired when two models are compared. An interval from
  resampling whole recording days is shown beside it, because frames from one day are alike.

## Comparisons and what I expect

A difference is claimed only if its 95% interval (over frames) excludes zero. Otherwise it is reported as "not decided".
Five comparisons are made without a correction for their number.

| | Comparison | Validation result | Expectation on the test frames |
| --- | --- | --- | --- |
| H1 | A against Cityscapes transfer, road | 0.799 against 0.613 | A better |
| H2 | A against IDD supervised, road | 0.799 against 0.800 | Not decided, within a few points |
| H3 | C against A, road | +2.1 points | C better, by about 1 to 3 points |
| H4 | C against A, ego | -1.8 points | C slightly lower; may not be decided |
| H5 | C against IDD supervised, road | +2.0 points | C higher; may not be decided |

- Expected range for A: road 0.76 to 0.83, ego 0.65 to 0.74. These are judgements, not calculations.
- The validation figures of C are probably a little too good: its label method was developed on those 50 frames.

## Rules

- `python eval/p8_test.py --split test` is run once and writes `results/p8_test.json`.
- If it stops with an error before writing a result, the error is fixed, the fix is logged in `docs/DECISIONS.md` and it
  is run again with the same models, thresholds and comparisons.
- All results are reported, whether they agree with the expectations or not.
- Failure gallery: A's 10 frames with the lowest road IoU and 10 with the lowest ego IoU, chosen by the script.
- Any change to a model or threshold after opening is reported as made after opening.
- Opposite lane is not part of this test. The same frames will be used once more for the P9 model, which must be
  pre-registered separately and will not be tuned on what is seen here.
- IDD val is not part of the lockbox; those scores are already in `results/p8.json`.
