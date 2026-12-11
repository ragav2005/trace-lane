# P1 results: week-1 kill switches

P1 is complete. The reasoning behind every decision is in `docs/DECISIONS.md`. The thresholds are frozen in `configs/gates.yaml` (`p1_kill_switches`, checked by `tests/test_gates_frozen.py`).

| Kill switch | Result | Key numbers |
| --- | --- | --- |
| Geometry (Test 1) | PASS | Bengaluru on the full gates. METEOR under Plan C (fixed lens, f 1000, auto pitch, each clip's median camera height): usable hours estimate 4.4 h, lower bound 2.74 h, floor 2.5 h |
| Labels (Test 2) | PASS | Ego strip on road 98/98, on a vehicle 0/98 (3 s definition); redone under the 30 m definition: 95/95 and 0/95. Oncoming precision 28/30 = 0.933 |
| Learnability (Test 3, as written) | FAIL, on record | Bengaluru only: IoU 0.231. Bengaluru + METEOR: 0.365. Threshold 0.5 |
| Learnability (evaluation set, driven-path labels) | PASS | Bengaluru + METEOR model: IoU 0.671 with 0.3 m tolerance (strict 0.624; clip-resampled 95% interval 0.60–0.73). Day 0.623, night 0.787. Bengaluru only: 0.422 (fail) |
| Thresholds frozen | Done | 24 provisional values locked as used |

## Why Test 3 failed and what replaced it

The Test 3 hand labels followed the lane centre, while the self-labels follow the path the car actually drove. On the Test 3 frames, even the self-labels reached only 0.54 IoU against the hand labels: the two paths sit on average 0.5 m apart, and on a 1.8 m strip that alone costs half the overlap. The owner fixed the definition (ego = driven path) and the question was asked again on new data, with a rule fixed before labelling:
- 60 frames (45 day, 15 night) from 29 clips no model trained on, at least 10 s from any Test 3 frame;
- hand-labelled as the driven path;
- each model scored once.

## Definitions in force after P1

- **Ego label:** the 1.8 m strip the car drives over the next 30 m, reached within 10 s. The span must lie inside usable segments, and the scale comes from GPS / VO over that span. Road users and the bonnet are ignore.
- **Clip acceptance:** METEOR clips must pass the Plan C clip checks. Bengaluru: path checks per 60 s chunk, plus each recording's median height in 0.8–1.9 m.
- **Model:** PIDNet-S, ImageNet start, 768×448, 40 epochs, official loss. Trained on 2516 Bengaluru + 3542 METEOR frames.

## Risks carried into P2–P3

1. **Yield:** 32–43% of METEOR clips pass the geometry checks. Usable hours may land near the 2.5 h floor.
2. **Night:** 3 of 24 night clips pass the geometry checks, and the night score comes from 7 lit clips only.
3. **Misses:** about 1 evaluation frame in 10 is a clear miss (IoU ≤ 0.12).

## Where things are

| What | Path |
| --- | --- |
| Run steps (VM) | `scripts/p1_test3.sh`, `scripts/p1_meteor_diag.sh` |
| Hand-label guide | `docs/P1_TEST3_GUIDE.md` |
| Label builder, audits | `labelling/ego_labels.py`, `labelling/oncoming_labels.py` |
| Training | `training/train_p1.py`, `training/p1_model.py`, `training/pidnet/` |
| Scoring | `eval/p1_learnability.py` (`--set test3` / `--set eval`) |
| Hand labels, models, outputs (not in git) | `data/p1_test3`, `data/p1_eval`, `data/p1_eval_night`, `runs/p1_train/*/final.pt`, `runs/p1_eval/*` |
