import os
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

BASE_DIR = os.path.dirname(__file__)
AUDIO_CSV = os.path.join(BASE_DIR, "audio_features.csv")
SPLIT_CSV = os.path.join(BASE_DIR, "video_split.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# Dataset

class AudioDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)  # for BCE

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# MLP model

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
        return self.net(x).squeeze(1)


# Helper to prepare data

def load_data():
    df_audio = pd.read_csv(AUDIO_CSV)
    df_split = pd.read_csv(SPLIT_CSV)[["video_id", "split"]]

    # merge to get split info
    df = df_audio.merge(df_split, on="video_id", how="inner")

    # figure out label column name & convert to 0/1
    if "label" in df.columns:
        label_col = "label"
    elif "child_theme" in df.columns:
        label_col = "child_theme"
    else:
        raise ValueError(f"Could not find label column in {df.columns}")

    y_raw = df[label_col]

    # handle bools / strings
    if y_raw.dtype == bool:
        y = y_raw.astype(int).values
    elif y_raw.dtype == object:
        y = y_raw.map(
            {"True": 1, "False": 0, "true": 1, "false": 0, True: 1, False: 0}
        ).astype(int).values
    else:
        # assume already 0/1 ints
        y = y_raw.astype(int).values

    # feature columns
    feature_cols = [c for c in df.columns if c.startswith("mfcc_")]
    X = df[feature_cols].values.astype(np.float32)

    # split into train / val using same split as video model
    train_mask = df["split"] == "train"
    val_mask = df["split"] == "val"

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]

    return (X_train, y_train), (X_val, y_val), feature_cols


# Metrics helper

def compute_metrics(y_true, y_pred_bin):
    acc = accuracy_score(y_true, y_pred_bin)
    prec = precision_score(y_true, y_pred_bin, zero_division=0)
    rec = recall_score(y_true, y_pred_bin, zero_division=0)
    f1 = f1_score(y_true, y_pred_bin, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_bin).ravel()
    spec = tn / (tn + fp + 1e-8)

    return {
        "acc": acc,
        "prec": prec,
        "rec": rec,
        "spec": spec,
        "f1": f1,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

# Training loop

def main():
    (X_train, y_train), (X_val, y_val), feature_cols = load_data()
    print(f"Train videos: {len(X_train)}, Val videos: {len(X_val)}")
    print(f"Feature dim: {len(feature_cols)}")

    train_ds = AudioDataset(X_train, y_train)
    val_ds = AudioDataset(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = AudioMLP(input_dim=len(feature_cols)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_f1 = 0.0
    best_path = os.path.join(MODEL_DIR, "best_audio_mfcc_mlp.pth")

    epochs = 20

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        running_loss = 0.0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)

            optimizer.zero_grad()
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * Xb.size(0)

        train_loss = running_loss / len(train_ds)

        # Eval
        model.eval()
        all_logits = []
        with torch.no_grad():
            for Xb, _ in val_loader:
                Xb = Xb.to(device)
                logits = model(Xb)
                all_logits.append(logits.cpu().numpy())

        all_logits = np.concatenate(all_logits)
        probs = 1 / (1 + np.exp(-all_logits))  # sigmoid
        y_pred_bin = (probs >= 0.5).astype(int)

        metrics = compute_metrics(y_val, y_pred_bin)

        print(f"\nEpoch {epoch}/{epochs}")
        print(f" Train loss: {train_loss:.4f}")
        print(
            f" Val - Acc: {metrics['acc']:.3f}, "
            f"Prec: {metrics['prec']:.3f}, "
            f"Rec/Sens: {metrics['rec']:.3f}, "
            f"Spec: {metrics['spec']:.3f}, "
            f"F1: {metrics['f1']:.3f}"
        )
        print(
            f" Confusion (tn, fp, fn, tp): "
            f"{metrics['tn']}, {metrics['fp']}, {metrics['fn']}, {metrics['tp']}"
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            torch.save(model.state_dict(), best_path)
            print(f" [SAVE] New best audio model with F1 = {best_f1:.3f}")

    print("\nTraining complete.")
    print(f"Best F1 on val: {best_f1:.3f}")
    print(f"Best model path: {best_path}")


if __name__ == "__main__":
    main()
