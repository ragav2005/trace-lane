# Licences

## This project

| What | Licence |
| --- | --- |
| Source code | [MIT](../LICENSE) |
| Released model (`models/`), automatic labels and hand labels | CC BY-NC-SA 4.0 |
| Sample clip, validation images and pictures in `docs/media/` and `docs/p5_examples/` | CC BY-NC-SA 4.0 (METEOR footage) |

The MIT licence covers the code only. The model and the footage come from METEOR, so they are for non-commercial use, need attribution and must be shared under the same licence.

## Code included in this repository

| Code | Folder | Licence |
| --- | --- | --- |
| [PIDNet](https://github.com/XuJiacong/PIDNet), by Jiacong Xu and others | `training/pidnet/` | [MIT](../training/pidnet/LICENSE) |

## Datasets

| Dataset | Licence | Used for |
| --- | --- | --- |
| [METEOR](https://huggingface.co/datasets/XijunWang/METEOR) | CC BY-NC-SA 4.0 | training, validation, test, demo |
| [Bengaluru Driving Dataset](https://huggingface.co/datasets/AdityaNG/BengaluruDrivingDatasetRaw) | MIT | training |
| [IDD](https://idd.insaan.iiit.ac.in/) | research use, see the portal terms | baseline only, not redistributed |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) | ODbL 1.0, © OpenStreetMap contributors | opposite-lane experiment, not redistributed |

## Tools and weights used to build the labels

None of these are included in the repository or needed to run the released model.

| Tool | Licence | Used for |
| --- | --- | --- |
| [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) | AGPL-3.0 | finding road users in the Bengaluru frames |
| [DPVO](https://github.com/princeton-vl/DPVO) | MIT | camera motion |
| [GeoCalib](https://github.com/cvg/GeoCalib) | Apache 2.0 | focal length of the IDD images (baseline) |
| [UniDepthV2](https://github.com/lpiccinelli-eth/UniDepth) | CC BY-NC 4.0 | depth |
| [DINOv2](https://github.com/facebookresearch/dinov2) | Apache 2.0 | road labels |
| PIDNet-S ImageNet weights | MIT (PIDNet repository) | starting point for training |
| PIDNet-S Cityscapes weights | MIT (PIDNet repository); Cityscapes is non-commercial | baseline only |
| [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM) | CC BY-NC-SA 4.0 | tried for camera motion, not used |

`labelling/autolabel/ego_lane.py` imports Ultralytics when it processes Bengaluru frames. If you distribute or host something that includes Ultralytics, its AGPL-3.0 terms apply to that.
