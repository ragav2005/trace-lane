<h1 align="center">trace-lane</h1>

<p align="center">
  <b>Ego-lane and road segmentation for Indian roads.</b><br>
  Trained without a hand-drawn training mask. Runs in real time on a laptop CPU.
</p>

<p align="center">
  <a href="LICENSE"><img alt="Code licence: MIT" src="https://img.shields.io/badge/code-MIT-15120F"></a>
  <a href="docs/LICENSES.md"><img alt="Model licence: CC BY-NC-SA 4.0" src="https://img.shields.io/badge/model-CC%20BY--NC--SA%204.0-15120F"></a>
  <img alt="Runtime: ONNX Runtime on CPU" src="https://img.shields.io/badge/runtime-ONNX%20CPU-15120F">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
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

trace-lane makes its own labels from ordinary dashcam video. The path the car drove is its lane, and ground that looks like that path is road.

| Road IoU | Ego-lane IoU | Speed | Model size | Training frames |
| :---: | :---: | :---: | :---: | :---: |
| **0.794** | **0.666** | **22.8 FPS** | **7.9 MB** | **49,182** |
| 0.602 for a Cityscapes model | on 197 test frames | Ryzen 7 5700U, no GPU | INT8 ONNX | labelled automatically |

## Quick start

No GPU, PyTorch or dataset download is needed. Run these from the repository root:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install numpy opencv-python onnxruntime pyyaml

python -m deploy.demo        # live overlay on a sample clip, press q to quit
python -m deploy.evaluate    # score the model on the 50 validation frames
```

The second command should print an IoU of 0.699 for the ego lane and 0.800 for the road, the same as in [`results/p10_deploy.json`](results/p10_deploy.json).

## Results

### Accuracy

The test set is 197 hand-labelled METEOR frames from recordings kept out of training. Models, thresholds and comparisons were [fixed in writing](docs/PREREGISTRATION.md) before the test was run. Brackets are 95% bootstrap intervals over frames.

| Model | Training labels | Road IoU | Road, day | Road, night | Ego-lane IoU |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A (released)** | automatic | **0.794** [0.777, 0.809] | 0.808 | 0.760 | **0.666** [0.636, 0.694] |
| C (more road labels filled in) | automatic | 0.820 [0.805, 0.834] | 0.832 | 0.797 | 0.664 [0.636, 0.690] |
| PIDNet-S trained on IDD | 6,993 images by hand | 0.783 [0.756, 0.807] | 0.818 | 0.701 | - |
| PIDNet-S trained on Cityscapes | by hand, European streets | 0.602 [0.560, 0.646] | 0.712 | 0.423 | - |

- **Against Cityscapes:** A is 19.2 points better on road.
- **Against IDD, trained on hand-labelled Indian images:** A's 1.1-point lead is too small to call. On IDD's own images the IDD model is far ahead, 0.921 to 0.736. Automatic labels win on the cameras they were made for, not everywhere.
- **Why A and not C:** C is better on road, but it lost more ego accuracy on the validation frames than a rule set before its training allowed.
- **Label noise:** when I labelled 30 frames twice, my own masks agreed at 0.918 for road and 0.767 for the ego lane. That is a rough ceiling for these scores.

### Speed

INT8 model, 768 × 448 input, one frame at a time, 8 threads on an AMD Ryzen 7 5700U. Timed from the decoded frame to the two masks, lens correction included.

| Run | p50 | p95 | p99 | FPS |
| :--- | :---: | :---: | :---: | :---: |
| Plugged in, 2,000 frames | 43.5 ms | 49.3 ms | 51.0 ms | 22.8 |
| Plugged in, 10 minutes | 44.6 ms | 50.4 ms | 52.3 ms | 22.0 |
| On battery, 2,000 frames | 47.9 ms | 54.0 ms | 55.8 ms | 20.5 |

The accuracy table above is for the model before INT8 conversion. On the validation frames, INT8 changes ego IoU by -0.5 points and road IoU by +0.6.

## How it works

<p align="center">
  <img src="docs/media/pipeline.png" width="520" alt="Pipeline from top to bottom: dashcam video and GPS, camera motion and scale, clip checks, ego-lane label and the road label made from it, 49,182 training frames, PIDNet-S training, and the INT8 model on the laptop CPU">
</p>

1. **Recover the drive.** DPVO tracks the camera, GPS gives the real scale, and UniDepthV2 helps find the ground.
2. **Keep only reliable video.** Clips where the tracking and GPS disagree are dropped. That leaves 2.7 of 13.3 hours.
3. **Label the ego lane.** The next 30 m the car drove are drawn onto the road as a 1.8 m wide strip.
4. **Label the road.** Ground that looks like the driven path, by DINOv2 features, becomes road. Unclear pixels are ignored.
5. **Train and shrink.** PIDNet-S learns both outputs and is converted to INT8 for the laptop. The heavy models are not needed any more.

**Where people were involved:** one light-condition tag per clip (day, dusk or night) to balance training, and 115 frames with bad strips listed for removal. Hand-drawn masks are used only to choose settings (50 validation frames) and for the final test (197 frames).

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
models/         the released model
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
