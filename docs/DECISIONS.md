# Engineering Decisions Log

## Locked Scope & Hardware Path
- **Decision 1 (Channel 3 = Road Only):** Third channel predicts paved/compacted carriageway (`road`), seeded from the central half of the ego footprint at 4–15 m. Mud shoulders and drivable fallback are excluded (`ignore`) so two-wheeler shoulder riding does not pollute road boundaries.
- **Decision 2 (Deployment Path B2 — AMD Ryzen 7 7500U CPU):** Deployed on Ubuntu laptop (`Ryzen 7 7500U`, 8 GB RAM) via ONNX Runtime CPU INT8 static quantization at `768×448` (target p99 ≤ 66 ms / 15 FPS). Bulk raw video (~70–95 GB) remains exclusively on GCP VM storage.

## Day-1 Schema Inspection Checklist (To Fill in P1/P2)
- [ ] **METEOR Intrinsics:** Does XML/annotation file include distortion coefficients, and is it per-car (MG Hector vs Maruti Ciaz) or per-clip?
- [ ] **METEOR GPS Rate:** Sampling frequency and frame timestamp alignment.
- [ ] **METEOR Box Annotations:** Annotated at full 30 fps or subsampled? Are cross-frame track IDs present?
- [ ] **Bengaluru Dataset:** Check `Calibration` folder in HF repo; verify strict timestamp continuity (no dropped frames).
