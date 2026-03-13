import os
import re
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def get_root():
    return os.path.dirname(os.path.abspath(__file__))


# Dataset class

class AdsSequenceDataset(Dataset):
    """Returns a fixed-length ordered sequence of frames for each video_id (ad)."""

    def __init__(self, frames_df: pd.DataFrame, seq_len: int = 32, transform=None):
        self.transform = transform
        self.seq_len = int(seq_len)

        # Expect columns: video_id, frame_path, label
        if "video_id" not in frames_df.columns:
            raise ValueError("frames_df must contain a 'video_id' column")
        if "frame_path" not in frames_df.columns:
            raise ValueError("frames_df must contain a 'frame_path' column")
        if "label" not in frames_df.columns:
            raise ValueError("frames_df must contain a 'label' column")

        # One label per video_id (assumes consistent label across frames)
        grouped = frames_df.groupby("video_id", sort=False)

        self.video_ids = []
        self.video_to_paths = {}
        self.video_to_label = {}

        # Prefer an explicit ordering column if present
        order_col = None
        for c in ["frame_idx", "frame_index", "frame_number", "frame_num", "idx"]:
            if c in frames_df.columns:
                order_col = c
                break

        for vid, g in grouped:
            g = g.copy()
            if order_col is not None:
                g = g.sort_values(order_col)
            else:
                # Fall back to natural frame order (e.g., adFrame_2 before adFrame_10).
                g = g.assign(
                    _frame_sort_key=g["frame_path"].astype(str).map(self._frame_sort_key)
                ).sort_values("_frame_sort_key")

            paths = g["frame_path"].astype(str).tolist()
            if len(paths) == 0:
                continue

            label = int(g["label"].iloc[0])

            self.video_ids.append(vid)
            self.video_to_paths[vid] = paths
            self.video_to_label[vid] = label

    @staticmethod
    def _frame_sort_key(path: str):
        base = os.path.basename(path)
        nums = re.findall(r"\d+", base)
        if nums:
            return (0, int(nums[-1]))
        return (1, base)

    def __len__(self):
        return len(self.video_ids)

    def _sample_indices(self, n_frames: int):
        """Uniformly sample seq_len indices from [0, n_frames-1] preserving order."""
        if n_frames <= 0:
            return []
        if n_frames >= self.seq_len:
            # Uniform spacing
            idxs = np.linspace(0, n_frames - 1, num=self.seq_len)
            idxs = np.round(idxs).astype(int).tolist()
            return idxs
        # If fewer frames than seq_len: repeat last frame
        idxs = list(range(n_frames))
        idxs.extend([n_frames - 1] * (self.seq_len - n_frames))
        return idxs

    def __getitem__(self, idx):
        vid = self.video_ids[idx]
        paths = self.video_to_paths[vid]
        label = self.video_to_label[vid]

        idxs = self._sample_indices(len(paths))
        frames = []
        for i in idxs:
            img_path = paths[i]
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            frames.append(image)

        # Shape: (T, C, H, W)
        frames = torch.stack(frames, dim=0)
        label = torch.tensor(label, dtype=torch.float32)
        return frames, label


# Metrics helper

def compute_binary_metrics(y_true, y_prob, threshold=0.5):
    """
    y_true: list/array of 0/1
    y_prob: array of probabilities between 0 and 1
    """
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)  # sensitivity
    f1 = f1_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "sensitivity": rec,
        "specificity": specificity,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


# Model helpers for time-aware sequence modeling
class ResNet18Backbone(nn.Module):
    """ResNet18 up to the penultimate layer -> embedding vector."""

    def __init__(self, weights=None):
        super().__init__()
        base = models.resnet18(weights=weights)
        self.feature_dim = base.fc.in_features
        base.fc = nn.Identity()
        self.net = base

    def forward(self, x):
        return self.net(x)


class TemporalGRUClassifier(nn.Module):
    """CNN backbone per-frame + GRU over time -> ad-level logit."""

    def __init__(self, backbone: ResNet18Backbone, hidden_size: int = 256, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.gru = nn.GRU(
            input_size=self.backbone.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, frames):
        """
        frames: (B, T, C, H, W)
        returns: (B, 1) logits
        """
        b, t, c, h, w = frames.shape
        x = frames.view(b * t, c, h, w)
        feats = self.backbone(x)  # (B*T, D)
        feats = feats.view(b, t, -1)  # (B, T, D)
        out, h_n = self.gru(feats)  # h_n: (num_layers, B, hidden)
        last = h_n[-1]  # (B, hidden)
        logits = self.head(last)  # (B, 1)
        return logits


# Main training loop

def main():
    root = get_root()
    frames_csv = os.path.join(root, "frames_child_theme.csv")
    split_csv = os.path.join(root, "video_split.csv")

    if not os.path.exists(frames_csv):
        raise FileNotFoundError(f"frames_child_theme.csv not found at {frames_csv}")
    if not os.path.exists(split_csv):
        raise FileNotFoundError(f"video_split.csv not found at {split_csv}")

    # Load frame-level data and video-level split
    frames_df = pd.read_csv(frames_csv)
    split_df = pd.read_csv(split_csv)

    # Join split info onto frames
    frames_df = frames_df.merge(
        split_df[["video_id", "split"]],
        on="video_id",
        how="inner"
    )

    train_df = frames_df[frames_df["split"] == "train"]
    val_df = frames_df[frames_df["split"] == "val"]

    print(f"Train frames: {len(train_df)}, Val frames: {len(val_df)}")
    print(f"Train ads: {train_df['video_id'].nunique()}, Val ads: {val_df['video_id'].nunique()}")

    # Class balance (ad-level) and loss weighting
    train_ad_labels = train_df.groupby("video_id")["label"].first().astype(int)
    pos_ads = int((train_ad_labels == 1).sum())
    neg_ads = int((train_ad_labels == 0).sum())

    # For BCEWithLogitsLoss, pos_weight > 1 increases the loss for positive examples.
    # Here we set pos_weight = (#neg / #pos). If positives are already more common,
    # this value can be < 1, which reduces the incentive to predict positives.
    pos_weight_value = (neg_ads / pos_ads) if pos_ads > 0 else 1.0

    print(f"Train ads pos={pos_ads}, neg={neg_ads}, pos_weight={pos_weight_value:.3f}")

    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError("Train or val set is empty. Check frames_child_theme.csv and video_split.csv.")

    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet
            std=[0.229, 0.224, 0.225],
        ),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    # Time-resolved / ad-level datasets (sequence of frames per video_id)
    seq_len = 32
    train_dataset = AdsSequenceDataset(train_df, seq_len=seq_len, transform=train_transform)
    val_dataset = AdsSequenceDataset(val_df, seq_len=seq_len, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Time-aware model: ResNet18 backbone + GRU over ordered frames
    backbone = ResNet18Backbone(weights=None)
    model = TemporalGRUClassifier(backbone=backbone, hidden_size=256, num_layers=1, dropout=0.0)
    model = model.to(device)

    pos_weight_tensor = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 5
    best_f1 = 0.0
    save_dir = os.path.join(root, "models")
    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, "best_resnet18_child_themes.pth")

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")

        # Train
        model.train()
        running_loss = 0.0

        for frames, labels in train_loader:
            frames = frames.to(device)  # (B, T, C, H, W)
            labels = labels.to(device).unsqueeze(1)  # (B, 1)

            optimizer.zero_grad()
            outputs = model(frames)  # logits (B, 1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * frames.size(0)

        epoch_loss = running_loss / len(train_dataset)
        print(f"Train loss: {epoch_loss:.4f}")

        # Validate
        model.eval()
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for frames, labels in val_loader:
                frames = frames.to(device)
                labels = labels.to(device).unsqueeze(1)

                outputs = model(frames)
                probs = torch.sigmoid(outputs)

                all_probs.extend(probs.cpu().numpy().flatten().tolist())
                all_labels.extend(labels.cpu().numpy().flatten().tolist())

        all_labels = [int(x) for x in all_labels]

        metrics = compute_binary_metrics(all_labels, all_probs, threshold=0.5)

        print(
            f"Val - "
            f"Acc: {metrics['accuracy']:.3f}, "
            f"Prec: {metrics['precision']:.3f}, "
            f"Rec/Sens: {metrics['recall']:.3f}, "
            f"Spec: {metrics['specificity']:.3f}, "
            f"F1: {metrics['f1']:.3f}"
        )
        print(
            f"Confusion matrix (tn, fp, fn, tp): "
            f"{metrics['tn']}, {metrics['fp']}, {metrics['fn']}, {metrics['tp']}"
        )

        # Save best model by F1
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model saved with F1 = {best_f1:.3f}")

    print("\nTraining complete (time-aware GRU model).")
    print(f"Best F1 on val: {best_f1:.3f}")
    print(f"Best model path: {best_model_path}")


if __name__ == "__main__":
    main()
