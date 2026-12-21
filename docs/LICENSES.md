# Licenses & Attribution Audit

| Component | Source | License | Project Consequence |
| :--- | :--- | :--- | :--- |
| **METEOR Dataset** | UMD GAMMA | CC BY-NC-SA 4.0 | Derived labels and trained model weights must be shared under non-commercial, share-alike terms |
| **Bengaluru Driving Dataset** | AdityaNG / Hugging Face | MIT | Permissive open-source use |
| **IDD (Indian Driving Dataset)** | IIIT Hyderabad | Research Use | Evaluation & supervised upper-bound baseline only; check portal terms before redistributing derived artifacts |
| **PIDNet** | Xu et al. (XuJiacong/PIDNet) | MIT | Model code vendored in `training/pidnet/` with its `LICENSE` |
| **PIDNet-S ImageNet checkpoint** | PIDNet authors (Google Drive link from the repo) | MIT (repo licence; no separate checkpoint licence found) | Pretraining only; sha256 pinned in `scripts/p1_test3.sh` |
| **PIDNet-S Cityscapes checkpoint** | PIDNet authors (Google Drive folder from the repo) | MIT (repo licence; no separate checkpoint licence found); trained on Cityscapes, whose terms are non-commercial | P7 direct-transfer baseline only; never used to initialise our model |
| **DINOv2 (`ViT-B/14`, `ViT-L/14`)** | Meta AI | Apache 2.0 | Relicensed Apache 2.0 (Aug 2023); verify exact checkpoint `LICENSE` file before release |
| **Ultralytics YOLO11** (`yolo11m.pt`) | Ultralytics | AGPL-3.0 | Offline auto-labelling only: Bengaluru road-user boxes set to ignore; repo remains open-source |
| **DPVO** | Princeton VL | MIT | Offline visual odometry |
| **GeoCalib** | CVG ETH | Apache 2.0 | Offline camera calibration |
| **UniDepthV2** | Piccinelli et al. | CC BY-NC 4.0 | Offline metric depth estimation (non-commercial research only) |
| **MASt3R-SLAM** | Murai et al. | CC BY-NC-SA 4.0 (inherits MASt3R; verify before release) | P1 diagnostic only (`p1_meteor_diag.sh mast3r30`); planned fallback pose estimator |
| **OpenStreetMap road data** | OpenStreetMap contributors (Overpass API) | ODbL 1.0 | Road direction for the opposite lane; credit "© OpenStreetMap contributors" wherever results or the demo are shown; the map tiles are not redistributed |
