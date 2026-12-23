<h1 align="center">trace-lane</h1>

<p align="center">
  <b>An automatic labelling pipeline for Indian roads, and the model it trained.</b><br>
  Dashcam video in, ego-lane and road masks out. No hand-drawn training masks, real time on a laptop CPU.
</p>

<p align="center">
  <a href="LICENSE"><img alt="Code licence: MIT" src="https://img.shields.io/badge/code-MIT-15120F"></a>
  <a href="docs/LICENSES.md"><img alt="Model and data licence: CC BY-NC-SA 4.0" src="https://img.shields.io/badge/model%20%26%20data-CC%20BY--NC--SA%204.0-15120F"></a>
  <img alt="Runtime: ONNX Runtime on CPU" src="https://img.shields.io/badge/runtime-ONNX%20CPU-15120F">
</p>

<p align="center">
  <a href="https://huggingface.co/ragavvignes/trace-lane"><img alt="Model on Hugging Face: trace-lane" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-trace--lane-FFD21E"></a>
  <a href="https://huggingface.co/datasets/ragavvignes/trace-lane-labels"><img alt="Dataset on Hugging Face: trace-lane-labels" src="https://img.shields.io/badge/%F0%9F%A4%97%20dataset-trace--lane--labels-FFD21E"></a>
</p>


<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#the-pipeline">The pipeline</a> ·
  <a href="#the-model">The model</a> ·
  <a href="#results">Results</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="docs/DECISIONS.md">Decision log</a>
</p>

| City traffic | Market road |
| :---: | :---: |
| ![Ego lane and road among autos, a jeep and a concrete mixer](docs/media/city.gif) | ![Ego lane and road among motorbikes and parked cars](docs/media/market.gif) |
| **Highway** | **Two-way road at dusk** |
| ![Ego lane and road among trucks and scooters](docs/media/highway.gif) | ![Ego lane and road at dusk](docs/media/dusk.gif) |

<p align="center"><i>Ego lane in green, road in blue. None of these recordings was used in training.</i></p>

## Overview

Many Indian roads have faded lane markings or none at all, and a model trained on European streets does badly on them. Drawing new training masks by hand is slow.

trace-lane skips the drawing. **The path the car drove is its lane, and ground that looks like that path is road.** From that idea, the pipeline in this repository labelled 49,182 frames automatically and trained a small model on them.


| Hand-drawn training masks | Road IoU | Ego-lane IoU | Speed | Model size |
| :---: | :---: | :---: | :---: | :---: |
| **0** | **0.794** | **0.666** | **22.8 FPS** | **7.9 MB** |
| 49,182 automatic ones | 0.602 for a Cityscapes model | 197 test frames | Ryzen 7 5700U, no GPU | INT8 ONNX |

## Quick start

No GPU, PyTorch or dataset download is needed. Run these from the repository root:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install numpy opencv-python onnxruntime pyyaml

python -m deploy.demo        # live overlay on a sample clip, press q to quit
python -m deploy.evaluate    # score the model on the 50 validation frames
```

The second command should print an IoU of 0.699 for the ego lane and 0.800 for the road, the same as in [`results/p10_deploy.json`](results/p10_deploy.json).

## The pipeline

<p align="center">
  <img src="docs/media/pipeline.png" width="560" alt="Flowchart in three stages. Recover the drive: lens correction, camera motion, ground plane, GPS scale, reliability checks. Auto-label: ego lane, other road users, road, filling undecided pixels. Train and shrink: PIDNet-S, then ONNX INT8 for the laptop CPU.">
</p>

### 1. Recover the drive

- **Lens:** every camera is turned into the same 60° view without distortion.
- **Motion:** DPVO tracks how the camera moved, and GPS turns that into metres.
- **Ground:** UniDepthV2 depth and tracked road points give the camera height and the ground plane.
- **Checks:** video where the tracking and GPS disagree is dropped. That leaves 2.7 of 13.3 hours.

### 2. Auto-label

- **Ego lane:** the next 30 m the car drove are drawn onto the ground as a 1.8 m wide strip.
- **Road users:** vehicles, people and animals are set to "ignore", not to "background".
- **Road:** DINOv2 describes each patch of the image. Patches that look like the ground just ahead of the car become road, clearly different ones become not road, and the rest is ignored.
- **Filling gaps:** a small classifier, trained only on these automatic labels, decides more of the ignored pixels. This gives the second road mask, `road_filled`.

Each frame ends up with its image, an ego-lane mask and two road masks. On 50 hand-labelled frames, 96.3% of the pixels marked road really were road (95.1% for `road_filled`). All of it is public as [trace-lane-labels](https://huggingface.co/datasets/ragavvignes/trace-lane-labels).

### 3. Train and shrink

- **Training:** PIDNet-S starts from ImageNet weights and learns both outputs for 40 epochs. Night frames are shown more often, and ignored pixels do not count.
- **Laptop:** the model is converted to INT8, from 30.6 to 7.9 MB. The large models above are only needed for labelling, never for driving video.

**Where people were involved:** light and road-layout tags for each clip, and 115 frames with bad strips listed for removal. Hand-drawn masks are used only to choose settings (50 validation frames) and for the final test (197 frames).

## The model

<p align="center">
  <img src="docs/media/architecture.png" width="560" alt="PIDNet-S: shared first layers, then a detail, a context and a boundary branch. PAPPM pools the context, Light-Bag fuses the three, and the output layer gives the ego lane and the road.">
</p>

The network is [PIDNet-S](https://github.com/XuJiacong/PIDNet) with 7.6 million parameters and three branches:

| Branch | Resolution | Job |
| :--- | :---: | :--- |
| Detail | 1/8 | keeps fine shapes, and takes only the context that helps |
| Context | down to 1/64 | sees the whole scene, pooled at several sizes |
| Boundary | 1/8 | finds edges, which decide how the other two are mixed |

I changed the output to two separate probabilities, because the ego lane is also road. A small extra loss teaches the network that rule: the ego lane should never be more likely than the road.

## Results

### Accuracy

The test set is 197 hand-labelled METEOR frames from recordings kept out of training. Models, thresholds and comparisons were [fixed in writing](docs/PREREGISTRATION.md) before the test was run. Brackets are 95% bootstrap intervals over frames.

| Model | Training labels | Road IoU | Road, day | Road, night | Ego-lane IoU |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **trace-lane** (A) | automatic | **0.794** [0.777, 0.809] | 0.808 | 0.760 | **0.666** [0.636, 0.694] |
| **trace-lane-road** (C) | automatic, `road_filled` | **0.820** [0.805, 0.834] | 0.832 | 0.797 | 0.664 [0.636, 0.690] |
| PIDNet-S trained on IDD | 6,993 images by hand | 0.783 [0.756, 0.807] | 0.818 | 0.701 | - |
| PIDNet-S trained on Cityscapes | by hand, European streets | 0.602 [0.560, 0.646] | 0.712 | 0.423 | - |

- **Against Cityscapes:** trace-lane is 19.2 points better on road.
- **Against IDD, trained on hand-labelled Indian images:** trace-lane-road is 3.7 points better (95% interval 1.7 to 5.9). The 1.1-point lead of trace-lane is too small to call.
- **On IDD's own images**, the IDD model is far ahead of trace-lane, 0.921 to 0.736. Automatic labels win on the cameras they were made for, not everywhere.
- **Why A is the main model:** C is better on road, but it lost more ego accuracy on the validation frames than a rule set before its training allowed. Both are on [Hugging Face](https://huggingface.co/ragavvignes/trace-lane).
- **Label noise:** when I labelled 30 frames twice, my own masks agreed at 0.918 for road and 0.767 for the ego lane. That is a rough ceiling for these scores.

### Speed

INT8 model, 768 × 448 input, one frame at a time, 8 threads on an AMD Ryzen 7 5700U. Timed from the decoded frame to the two masks, lens correction included.

| Run | p50 | p95 | p99 | FPS |
| :--- | :---: | :---: | :---: | :---: |
| Plugged in, 2,000 frames | 43.5 ms | 49.3 ms | 51.0 ms | 22.8 |
| Plugged in, 10 minutes | 44.6 ms | 50.4 ms | 52.3 ms | 22.0 |
| On battery, 2,000 frames | 47.9 ms | 54.0 ms | 55.8 ms | 20.5 |

The accuracy table above is for the model before INT8 conversion. On the validation frames, INT8 changes ego IoU by -0.5 points and road IoU by +0.6.

## What did not work

**Opposite lane.** I tried four ways to find the oncoming lane and none passed its limit. The best one joins model C with OpenStreetMap. It cut false lanes from 102 to 14 of 106 frames, but reached an IoU of 0.370 against a limit of 0.50, so it is not in the released model. The [decision log](docs/DECISIONS.md) has the details.

**Typical mistakes of the released model:**

![Four failures: concrete median, unlit verges, two turns](docs/media/failures.jpg)

<p align="center"><i>Green: correct. Red: marked wrongly. Blue: missed.</i></p>

- **Concrete medians** are marked as road in 5 of the 10 worst road frames.
- **Turns:** in 8 of the 12 weakest frames with a visible ego lane, the road bends but the lane is drawn straight on.
- **Dark roads:** unlit verges and deep shadow are confused with road.
- **Dense queues:** when a vehicle is close ahead, the lane is drawn over it.

## Limitations

- This is a research project. Do not use it to drive a car.
- The test frames come only from METEOR, and one person drew all the hand labels.
- "Real time" means the laptop above, not an embedded board.
- The model expects a 60° wide view without lens distortion. Other cameras need their own lens maps.

## Next steps

- **Opposite lane:** keep this model frozen and train a small extra head on lanes from the nuScenes maps, which store the driving direction. It will need new test frames.
- **Turns:** use several frames instead of one.
- **Hardware:** try an embedded board.


## Repository

```
labelling/
  geometry/     lens, camera motion, scale and ground
  ingest/       reading and listing the datasets
  autolabel/    ego-lane, road and opposite-lane labels
  handlabel/    tools for the validation and test frames
training/       PIDNet-S and the training loops
evaluation/     scoring, comparisons and bootstrap intervals
deploy/         export, speed test, demo and evaluation
scripts/        the pipeline steps
configs/        every setting and pass limit
results/        every reported number, by phase
models/         the released INT8 model
docs/           decision log, test plan, labelling guide, licences
tests/          automated tests
```

<details>
<summary><b>Run the tests or rebuild the model</b></summary>

<br>

```bash
make setup-laptop    # creates .venv-laptop with CPU PyTorch
make test
```

Rebuilding the labels and the model needs a GPU and the datasets. The main scripts in `scripts/` run in this order: `inventory`, `geometry`, `ego_labels`, `test_set`, `road_labels`, `baselines`, `train`. Run one without arguments to see its steps.

</details>

## Licence

The code is under the [MIT licence](LICENSE). The model, the labels and the footage come from [METEOR](https://huggingface.co/datasets/XijunWang/METEOR) and are under **CC BY-NC-SA 4.0**: non-commercial, with attribution, shared under the same licence. Map experiments use data © OpenStreetMap contributors. Everything else is listed in [`docs/LICENSES.md`](docs/LICENSES.md).
