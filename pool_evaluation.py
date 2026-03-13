import os
import re
import glob
import math
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torchvision import models, transforms



PROJECT_DIR = "/Users/fawwaz/Downloads/M2K Package for Fawwaz/m2k_child_themes"
TEMP_DATA_DIR = os.path.join(PROJECT_DIR, "temp_data")
SPLIT_CSV = os.path.join(PROJECT_DIR, "video_split.csv")
LABELS_XLSX = os.path.join(PROJECT_DIR, "Labeled Data.xlsx")

MODEL_PATH = os.path.join(PROJECT_DIR, "models", "best_resnet18_child_themes.pth")

FRAMES_PER_AD = 32
THRESHOLD = 0.5


LABEL_COL_CANDIDATES = [
    "Child Themes/Visual Design",
    "Child Themes / Visual Design",
    "Child themes/visual design",
    "child_themes",
]

# helpers
def find_id_column(df: pd.DataFrame) -> str:
    candidates = ["youtube_id", "YouTube ID", "youtubeId", "video_id", "videoid", "id"]
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"Could not find a YouTube ID column. Columns are: {list(df.columns)}")

def natural_key(path: str):
    # sorts like adFrame_2 < adFrame_10
    base = os.path.basename(path)
    nums = re.findall(r"\d+", base)
    return int(nums[-1]) if nums else 0

def sample_frames(frame_paths, k: int):
    frame_paths = sorted(frame_paths, key=natural_key)
    n = len(frame_paths)
    if n == 0:
        return []
    if n <= k:
        return frame_paths
    # evenly spaced indices
    idxs = np.linspace(0, n - 1, k).round().astype(int)
    return [frame_paths[i] for i in idxs]

def load_labels_map(labels_xlsx: str) -> dict:
    df = pd.read_excel(labels_xlsx, sheet_name=0)
    # find YouTube ID column
    id_col = find_id_column(df)

    label_col = None
    for c in LABEL_COL_CANDIDATES:
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        raise KeyError(f"Could not find label column. Tried: {LABEL_COL_CANDIDATES}. Columns: {list(df.columns)}")

    # normalize labels to 0/1
    def to01(x):
        if isinstance(x, bool):
            return int(x)
        if isinstance(x, (int, float)) and not math.isnan(x):
            return int(x)
        s = str(x).strip().lower()
        return 1 if s in ["true", "1", "yes", "y"] else 0

    out = {}
    for _, row in df.iterrows():
        yt = str(row[id_col]).strip()
        if yt and yt != "nan":
            out[yt] = to01(row[label_col])
    return out

def build_model(device):
    # binary classifier on resnet18
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    return model

def frame_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

@torch.no_grad()
def frame_probs(model, frame_paths, device):
    tfm = frame_transform()
    probs = []
    for p in frame_paths:
        img = Image.open(p).convert("RGB")
        x = tfm(img).unsqueeze(0).to(device)
        logit = model(x).squeeze(0).squeeze(0)
        prob = torch.sigmoid(logit).item()
        probs.append(prob)
    return np.array(probs, dtype=np.float32)

def pool_probs(probs: np.ndarray, mode="mean", topk=5):
    if len(probs) == 0:
        return None
    if mode == "mean":
        return float(probs.mean())
    if mode == "max":
        return float(probs.max())
    if mode == "topk_mean":
        k = min(topk, len(probs))
        return float(np.sort(probs)[-k:].mean())
    if mode == "weighted_late":
        # slightly more weight to later frames
        w = np.linspace(0.7, 1.3, len(probs))
        w = w / w.sum()
        return float((probs * w).sum())
    raise ValueError(f"Unknown pooling mode: {mode}")

def metrics_from_counts(tn, fp, fn, tp):
    acc = (tp + tn) / max(1, (tp + tn + fp + fn))
    prec = tp / max(1, (tp + fp))
    rec = tp / max(1, (tp + fn))     # sensitivity
    spec = tn / max(1, (tn + fp))
    f1 = (2 * prec * rec) / max(1e-9, (prec + rec))
    return acc, prec, rec, spec, f1

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    split_df = pd.read_csv(SPLIT_CSV)
    id_col = find_id_column(split_df)
    if "split" not in split_df.columns:
        raise KeyError(f"'split' column not found in {SPLIT_CSV}. Columns: {list(split_df.columns)}")

    labels = load_labels_map(LABELS_XLSX)
    model = build_model(device)

    val_rows = split_df[split_df["split"].astype(str).str.lower().eq("val")]
    val_ids = [str(x).strip() for x in val_rows[id_col].tolist()]

    pooling_modes = ["mean", "topk_mean", "weighted_late", "max"]
    for mode in pooling_modes:
        tn = fp = fn = tp = 0
        missing = 0

        for yt in val_ids:
            y = labels.get(yt, None)
            if y is None:
                continue

            frames = glob.glob(os.path.join(TEMP_DATA_DIR, yt, "adFrame_*.png"))
            frames = sample_frames(frames, FRAMES_PER_AD)
            if len(frames) == 0:
                missing += 1
                continue

            probs = frame_probs(model, frames, device)
            score = pool_probs(probs, mode=mode, topk=5)
            pred = 1 if score is not None and score >= THRESHOLD else 0

            if pred == 1 and y == 1: tp += 1
            elif pred == 1 and y == 0: fp += 1
            elif pred == 0 and y == 1: fn += 1
            else: tn += 1

        acc, prec, rec, spec, f1 = metrics_from_counts(tn, fp, fn, tp)
        print("\n--- Pooling:", mode, "---")
        print(f"Missing ads (no frames found): {missing}")
        print(f"Confusion (tn, fp, fn, tp): {tn}, {fp}, {fn}, {tp}")
        print(f"Acc: {acc:.3f}  Prec: {prec:.3f}  Sens: {rec:.3f}  Spec: {spec:.3f}  F1: {f1:.3f}")

if __name__ == "__main__":
    main()