# M2K Child Themes - Deliverables for #1 and #3

This repo contains semester project deliverables for:
- #1: Inclusion of audio in the training/evaluation pipeline
- #3: Time-resolved modeling at the ad level (ordered frame sequences)

## What Was Added

### #1 Audio Inclusion
- `audio_features.py`: extracts WAV audio and computes MFCC features.
- `train_audio_model.py`: trains an audio-only MLP classifier.
- `audio_eval.py`: evaluates the audio model on validation split and writes metrics artifacts.
- `audio_infer.py`: runs audio inference on an unseen `video_id`.

### #3 Time-Resolved Data
- `train_model.py`: ad-level temporal model (`ResNet18 backbone + GRU`) over ordered frame sequences.
- `temporal_eval.py`: evaluates temporal model on validation split and writes metrics artifacts.
- `temporal_infer.py`: runs temporal inference on an unseen `video_id`.
- `train_model.py` also includes natural numeric frame ordering for robust sequence order.

## Final Validation Results

| Model | Accuracy | Precision | Recall | Specificity | F1 |
|---|---:|---:|---:|---:|---:|
| #1 Audio (MFCC + MLP) | 0.623 | 0.619 | 1.000 | 0.028 | 0.765 |
| #3 Temporal (ResNet18 + GRU) | 0.574 | 0.667 | 0.607 | 0.521 | 0.636 |

### Confusion Matrices
- Audio: `TN=2, FP=69, FN=0, TP=112`
- Temporal: `TN=37, FP=34, FN=44, TP=68`

## Results Artifacts

### #1 Audio
- `results/audio_val_metrics.json`
- `results/audio_val_metrics.csv`
- `results/audio_infer_nhnVKwmZEVE.json`

### #3 Temporal
- `results/temporal_val_metrics.json`
- `results/temporal_val_metrics.csv`
- `results/temporal_infer_nhnVKwmZEVE.json`

## How To Run

From repo root:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### #1 Audio

```bash
python audio_features.py
python train_audio_model.py | tee results/audio_train.log
python audio_eval.py
python audio_infer.py <VIDEO_ID> --out-json results/audio_infer_<VIDEO_ID>.json
```

### #3 Temporal

```bash
python train_model.py | tee results/temporal_train.log
python temporal_eval.py
python temporal_infer.py <VIDEO_ID> --out-json results/temporal_infer_<VIDEO_ID>.json
```

## Notes
- Large/generated artifacts are excluded via `.gitignore` (e.g., `temp_data/`, rebuildable CSVs, logs).
