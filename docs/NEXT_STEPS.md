# Next steps

Ideas for the next version, mostly about the opposite lane. This is not a fixed plan: start with whichever idea looks best, skip what does not fit, and add new ones.

## Where things stand

The model finds the ego lane and the road. The opposite lane was tried four ways and is not in the released model. The full story is under P9 in the [decision log](DECISIONS.md).

These are the numbers to remember (IoU for the opposite lane):

| What | Validation (50) | Test (197) |
| --- | :---: | :---: |
| Rule: all road right of the ego lane | 0.436 | 0.268 |
| Same rule, plus OpenStreetMap | 0.582 | 0.370 |
| Same rule, told by hand which roads are two-way | 0.598 | **0.444** |
| Trained third output | 0.334 | not run |
| My own labels, drawn twice | | 0.684 |

The limit was 0.50. The rules use version C's ego lane and road. The last row comes from 30 frames.

What I take from this:

- **It is two problems.** Is there an opposite lane at all, and where exactly is it? Even with a perfect answer to the first, the rule stops at 0.444. A better map alone will not be enough.
- **Divided roads are the big gap.** On the test frames where the map says two-way, the rule plus map scores 0.568. Frames where the map says one-way hold 61% of the missed pixels, and in many of them the opposite lane is on the far side of a divider. I worked this out after the test, so treat it as a hint and not as a result.
- **The training labels were the weak part, not the network.** Only 36 clips were two-way, 25 of them from Bengaluru, and none was at night.
- **The third output did not measurably hurt the other two.** Splitting the model is about safety, not about fixing a fight between outputs.
- **The validation frames were too easy.** The map rule fell from 0.582 to 0.370 on the test.

## Decide this first: what counts as the opposite lane?

My hand labels count the far side of a divided road. The third output was trained the other way round: divided roads were marked as having no opposite lane. So it was partly tested on something it had been taught to ignore.

- **Option 1: only lanes with no divider in between.** This is what matters for safety, because those are the lanes an oncoming car can cross from. It is also the easier target.
- **Option 2: every lane with oncoming traffic, divider or not.** This is closer to how people see the road, but the model has to find a separate strip that is often half hidden.
- **Option 3: two classes,** "opposite" and "opposite behind a divider". Most useful, and needs the most labels.

I would start with option 1. Whichever it is, the training labels, the hand labels and the test must all use the same one. Changing it later means relabelling.

## Main idea: a small extra head

Keep the released model exactly as it is and teach a small new part to find the opposite lane.

```
frame -> trace-lane (frozen) -> ego lane, road        same as today
               |
               +-> small head -> opposite lane        the only part that learns
```

Why I like it:

- Ego lane and road cannot get worse, because nothing in them changes.
- It is cheap. The head would read the fused features just before the output layer (128 channels, 56 × 96). A head the size of the current output layer has about 148,000 weights, next to 7.6 million in the model. In a rough PyTorch test, heads of 32 to 128 channels added 2 to 4 ms. The slowest 1% of frames now start at 51 ms and the limit is 66 ms, so there is room. Measure it again after INT8.
- It trains quickly, since the big part is frozen.

Things to get right:

- Keep the frozen part in `eval()` mode. Otherwise its batch-norm statistics move and the ego lane and road change without any warning.
- Before and after training, check that the ego and road outputs are identical.
- Only accept opposite-lane pixels that are also road. The ego lane may overlap it, for example while overtaking.
- If the head cannot learn, the frozen features may be missing the information. Then try features from the context branch too, or unfreeze only the last fusion block and accept the extra checks.

**Try this first.** Train the head on the 50 validation frames, always scoring frames from recordings it has not seen. It takes little work and needs no new data. For option 1, leave out the two frames listed under `val_across_median` in `configs/gates.yaml`, where the opposite lane is behind a divider. The rule with the released model gets 0.419 there. With so few frames it is only a hint, but if the head is nowhere near that, look at the features before collecting data.

## Where the labels could come from

### nuScenes maps (my first choice)

[nuScenes](https://www.nuscenes.org/nuscenes) has 1,000 scenes of 20 seconds from Boston and Singapore. Singapore drives on the left, like India. Its map has lane shapes and the driving direction of each lane, and the camera position is known, so the lanes can be drawn into the picture.

How it could work:

1. Take the front camera frames and the car's position.
2. Find the lanes nearby. Compare each lane's direction with the car's: roughly opposite means opposite lane.
3. Draw those lanes into the image and remove everything hidden by other road users. The dataset has 3D boxes for them.
4. Warp the image to our 60° view, 960 × 544.
5. Look at 100 random frames by eye before training anything.

Watch out for:

- The car's position is flat (height is always 0), so lanes drift on slopes. Limit the distance or skip hilly spots.
- Lanes behind a divider also point the other way. The map alone may not say that a divider is there, so check this in the 100 frames.
- Skip junctions at first. Direction is messy there.
- Singapore is far tidier than our roads, so a drop on Indian video is likely.
- Boston drives on the right. Mirroring those images gives left-hand traffic, but also mirrored signs. Worth one experiment.
- The licence is CC BY-NC-SA 4.0 with extra terms. That fits this project, but read the terms before publishing weights.

The honest wording would be "no hand labels of my own", because people at nuScenes drew the map.

### Better use of my own video

- **Stack a whole clip.** One oncoming car marks one thin strip. All oncoming cars in a clip, placed on the same ground plane, could mark the full lane, which can then be drawn into every frame. [TrackletMapper](https://arxiv.org/abs/2209.05247) does something similar for roads and pavements. The weak point is quantity: the last try found only 69 usable tracks in 304 clips.
- **Find more two-way roads first.** OpenStreetMap can list METEOR clips on two-way roads before any heavy work is done. This could help every idea here, above all for night.
- **Teach with the map rule.** Use rule plus map as rough labels, but only where the map is sure and an oncoming car was seen. This can copy the rule's mistakes, so compare it with the rule and not with zero.

### A few hundred hand labels

Simple, and likely the most reliable. Around 300 two-way frames, a third of them at night, picked from many different roads. The catch is that the opposite lane could no longer be called automatic. The ego lane and road still could. It also works as a small top-up after nuScenes.

### Other datasets

| Dataset | Useful for | Catch |
| --- | --- | --- |
| [nuPlan](https://www.nuscenes.org/nuplan) | much more driving, with maps, partly in Singapore | very large, most of it from Las Vegas |
| [Argoverse 2](https://argoverse.org/av2.html) | maps with traffic direction | US cities, drives on the right |
| [OpenLane-V2](https://github.com/OpenDriveLab/OpenLane-V2) | lane centre lines with direction, ready to use | lines and not areas; built on nuScenes and Argoverse 2 |
| BDD100K | not a fit | its "alternative" area is any lane you could move into, not oncoming traffic |

## Other ideas for the model

- **Ask the easy question first.** A tiny yes/no output, "is there an opposite lane here?", averaged over a few seconds. It attacks false lanes, which the plain rule drew in 102 of 106 frames that have none. The layout tags in `results/p9_clip_layout.csv` can train it.
- **Use the map as a hint, not a switch.** Give the head the map's answer (one-way, two-way, unknown) as an extra input. On the test the map said one-way in 38 of the 91 frames that did have an opposite lane, so it must be allowed to be wrong. Some of those are divided roads, where the map stores each side as its own one-way road.
- **Predict the dividing line.** Instead of a full area, predict where the opposite lane starts in each image row. The road output gives the rest. It is a smaller thing to learn and hard to get badly wrong.
- **Use a few frames.** Oncoming cars are obvious in motion and hard to spot in one picture. Smoothing the output over time is nearly free. Feeding in features from half a second ago is the next step up.
- **Start from version C.** Its road is better (0.820 against 0.794), and it gave the best map result. The price is a slightly weaker ego lane in 8-bit.

## Before trusting a new result

- **Label new test frames,** with the definition chosen above. The current 197 have already been used for this output. Around 150 should do, from new recordings, with enough two-way roads and night. Get them before training.
- **Write the limit down first,** like in [`PREREGISTRATION.md`](PREREGISTRATION.md). 0.50 is still a fair target. Two labellings of the same frame only agree at 0.684, so do not expect 0.80.
- **Always compare with the simple rule.** If a trained head cannot beat "road right of the ego lane", it is not worth shipping.
- **Report false lanes separately.** Drawing a lane where there is none is the worst mistake here.

## Where to touch the code

| Job | File |
| --- | --- |
| Add the head | `training/model.py`, reading the output of `dfm` in `training/pidnet/pidnet.py` |
| Train it | `training/train.py` already handles a third output with `--layout`; a frozen version needs its own small script |
| Draw lanes into the image | `project` and `strip_mask` in `labelling/autolabel/ego_lane.py` |
| Warp another camera to our view | `labelling/geometry/camera.py` |
| Map answer for a frame | `labelling/autolabel/road_map.py` |
| Score against the rule | `evaluation/score_opposite.py`, `evaluation/score_road_map.py` |
| Hand-label frames | `labelling/handlabel/frame_tool.py`, layer 3 is the opposite lane |
| Export to the laptop | `deploy/export.py`, which now expects exactly two outputs |
| Settings and limits | `configs/gates.yaml` |

The training frames and labels are on [Hugging Face](https://huggingface.co/datasets/ragavvignes/trace-lane-labels), and `labelling/hub.py` puts them back where the code expects them. The hand labels, geometry and checkpoints are in my private archive, whose guide has the restore steps.

## Not about the opposite lane

- **Turns.** The ego lane is often drawn straight on in bends. More turning clips in training, or a few frames as input, are the first things to try.
- **Medians and verges.** Concrete dividers and unlit verges are marked as road. A few hundred examples of exactly these would say whether it is a data problem.
- **Other cameras.** Try a phone or dashcam that is in neither dataset. This is the best test of whether the model is useful to anyone else.
- **Small hardware.** A Raspberry Pi 5 or a Jetson would show what "edge" really means here.
