# ModCam — Multimodal RGB, rPPG, and Thermal Analysis System

**Author:** İhsan Tuna Duman  
**School:** Teknopark Istanbul Vocational and Technical Anatolian High School, Türkiye  
**Event:** Exporecerca Jove 2027 (Software Development Category)

## Overview
ModCam is a low-cost (~20,000 TL), privacy-first multimodal software prototype designed to help school counselors identify prolonged emotional distress trends proactively. Running entirely on CPU (Python 3.11, OpenCV, ONNX Runtime), it combines:
1. **Contactless Physiology:** Green-channel rPPG heart-rate estimation (zero-padded FFT, `<0.5 BPM` resolution) and ocular iris ratio tracking.
2. **Facial Expressions & Calibration:** MediaPipe Face Landmarker (478 landmarks, 52 Action Unit blendshapes) and EfficientNet-B0 (`enet_b0_8_best_vgaf.onnx`) with anatomical muscle verification (AU4/AU9/AU24 anger, AU15/AU1/AU43 sadness median filter), AU6 smile–tension decoupling, and 5-second personal baseline calibration.
3. **Thermal Stress Index (TSI):** Homography-ready 4-point thermal analysis validated offline on the UWSTF Topdon TC001 dataset (`n = 640` images).
4. **Distance-Adaptive ROI Tracking:** Cascaded tracked ROI → full frame → Haar Cascade ROI → upper crops for 1.5–2.0 m doorway monitoring.
5. **Privacy-by-Design Longitudinal Module:** Salted SHA-256 pseudonym tokens, days 1–5 rolling Z-score baseline triage, and automated 14-day data purging.

## Folder Structure
```text
ModCam/
├── README.md
├── requirements.txt
├── src/                                  # Active Python source code
│   ├── modcam_live.py                    # Real-time webcam / thermal-ready analyzer
│   ├── batch_video_analysis.py           # Multi-distance video evaluation pipeline
│   ├── longitudinal_tracker.py           # 14-day Z-score & auto-purge module + unit tests
│   ├── personal_classifier_trainer.py    # 60-feature personal logistic regression trainer
│   ├── thermal_offline_eval.py           # Offline UWSTF thermal dataset evaluator
│   ├── generate_report_assets.py         # Publication figure generator (300 DPI Arial)
│   └── build_report_docx.py              # 3-page report generator (.docx / .pdf)
├── models/                               # Pretrained ONNX / MediaPipe / local models
│   ├── enet_b0_8_best_vgaf.onnx
│   ├── face_landmarker.task
│   └── personal_emotion_model.npz
├── data/                                 # Anonymized logs & offline thermal dataset
│   ├── live_desktop_logs.csv             # 70 cm desktop validation logs (n = 130 windows)
│   ├── thermal_uwstf_results.csv         # Offline UWSTF evaluation results (n = 640)
│   ├── thermal_dataset_uwstf/            # (Download from Zenodo 15830552; see below)
│   └── video_analysis_results/           # Multi-distance CSV/JSON summaries & grid
├── report/                               # Submission report & figures
│   ├── ModCam_Exporecerca_Jove_2027_Report.pdf
│   ├── ModCam_Exporecerca_Jove_2027_Report.docx
│   └── figures/
│       └── fig1_multimodal_results.png
└── docs_and_assets/                      # Doorway geometry, thermal specs & references
```

## Quick Start
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the live prototype (press `n` after 5 s for personal baseline calibration, `r` to reset, `q` to quit):
   ```bash
   python src/modcam_live.py
   ```
3. Run the 14-day privacy & Z-score unit tests:
   ```bash
   python src/longitudinal_tracker.py
   ```
4. Reproduce the offline UWSTF thermal evaluation:
   ```bash
   python src/thermal_offline_eval.py
   ```

## Privacy-by-Design Note
In accordance with GDPR/KVKK data-minimization and privacy-by-design principles, **raw multi-distance participant `.MOV` videos are intentionally omitted from this archive** (and kept offline). Only anonymized numerical logs, statistical summaries, and reference evaluation outputs are included.

## External Thermal Dataset (UWSTF)
The 640-image public thermal dataset used for offline TSI validation is not duplicated in this repository; download `UWSTF.zip` directly from [Zenodo Record 15830552](https://zenodo.org/records/15830552) and extract it into `data/thermal_dataset_uwstf/` to reproduce `python src/thermal_offline_eval.py`. All computed evaluation outputs are already saved in `data/thermal_uwstf_results.csv`.
