import os
import glob
import math

import pandas as pd
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

ID_COL_FRAMES = "youtube_id"
ID_COL_AUDIO  = "video_id"

# Paths
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_DATA_DIR = os.path.join(ROOT_DIR, "temp_data")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

VIDEO_SPLIT_CSV = os.path.join(ROOT_DIR, "video_split.csv")
AUDIO_FEATURES_CSV = os.path.join(ROOT_DIR, "audio_features.csv")

VISION_MODEL_PATH = os.path.join(MODELS_DIR, "best_resnet18_child_themes.pth")
AUDIO_MODEL_PATH = os.path.join(MODELS_DIR, "best_audio_mfcc_mlp.pth")


# Audio model
class AudioMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1)  # output logits for BCEWithLogitsLoss
        )

    def forward(self, x):
        return self.net(x)


# Vision transforms (should match train_model.py as closely as possible)
vision_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def load_vision_model(device):
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 1)
    state = torch.load(VISION_MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def load_audio_model(device, input_dim=20):
    model = AudioMLP(input_dim=input_dim)
    state = torch.load(AUDIO_MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def eval_fusion(weight_vision=0.7, weight_audio=0.3, threshold=0.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load csvs
    video_df = pd.read_csv(VIDEO_SPLIT_CSV)
    audio_df = pd.read_csv(AUDIO_FEATURES_CSV)

    # Expecting columns: ["youtube_id", "split", "label"] in video_split.csv
    # and ["youtube_id", "label", mfcc_0, ..., mfcc_N] in audio_features.csv

    # Filter to val split
    val_videos = video_df[video_df["split"] == "val"].copy()

    # Inner join so we only evaluate videos that have BOTH audio & vision
    merged = pd.merge(
        val_videos,
        audio_df,
        left_on=ID_COL_FRAMES,
        right_on=ID_COL_AUDIO,
        how="inner",
    )
    print(f"Val videos with both audio + frames: {len(merged)}")

    if merged.empty:
        print("No overlapping videos between val split and audio_features.csv")
        return

    print(f"Val videos with both audio + frames: {len(merged)}")

    # Determine audio feature columns (mfcc_0, mfcc_1, ...)
    feature_cols = [c for c in merged.columns if c.startswith("mfcc_")]
    input_dim = len(feature_cols)
    print(f"Detected {input_dim} audio feature dims")

    # Load models
    vision_model = load_vision_model(device)
    audio_model = load_audio_model(device, input_dim=input_dim)

    # Metrics counters
    tp = fp = tn = fn = 0

    # Loop over videos
    for _, row in merged.iterrows():
        youtube_id = row[ID_COL_FRAMES]
        label = int(row["label"])  # 0 or 1

        # Vision: aggregate frame logits for this video
        video_dir = os.path.join(TEMP_DATA_DIR, youtube_id)
        frame_paths = sorted(glob.glob(os.path.join(video_dir, "adFrame_*.png")))

        if not frame_paths:
            # No frames found -> skip this video
            print(f"[WARN] No frames found for {youtube_id}, skipping.")
            continue

        vision_logits = []

        with torch.no_grad():
            for fp in frame_paths:
                img = Image.open(fp).convert("RGB")
                img_tensor = vision_transform(img).unsqueeze(0).to(device)
                logit = vision_model(img_tensor)  # shape (1, 1)
                vision_logits.append(logit.item())

        # Aggregate frame-level logits: mean
        if len(vision_logits) > 0:
            vision_logit = float(np.mean(vision_logits))
        else:
            # Fallback, though we should never get here
            vision_logit = 0.0

        # Audio: pass MFCCs through MLP
        mfcc_vec = row[feature_cols].values.astype(np.float32)
        mfcc_tensor = torch.from_numpy(mfcc_vec).unsqueeze(0).to(device)  # (1, input_dim)

        with torch.no_grad():
            audio_logit = audio_model(mfcc_tensor).item()

        # Fusion in logit space
        fused_logit = weight_vision * vision_logit + weight_audio * audio_logit
        fused_prob = sigmoid(fused_logit)

        pred = 1 if fused_prob >= threshold else 0

        # Update confusion matrix
        if label == 1 and pred == 1:
            tp += 1
        elif label == 1 and pred == 0:
            fn += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 0 and pred == 0:
            tn += 1

    # Compute metrics
    total = tp + tn + fp + fn
    if total == 0:
        print("No videos evaluated. Check paths and CSVs.")
        return

    acc = (tp + tn) / total
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    print("\n=== Fusion Evaluation (video-level) ===")
    print(f"Videos evaluated: {total}")
    print(f"Confusion matrix (tn, fp, fn, tp): {tn}, {fp}, {fn}, {tp}")
    print(f"Accuracy:  {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall:    {rec:.3f}")
    print(f"Specificity: {spec:.3f}")
    print(f"F1:        {f1:.3f}")


if __name__ == "__main__":
    eval_fusion(weight_vision=0.7, weight_audio=0.3, threshold=0.5)
