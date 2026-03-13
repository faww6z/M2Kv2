import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

import torch

from train_audio_model import AudioMLP


def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    spec = tn / (tn + fp + 1e-8)

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "specificity": float(spec),
        "f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def load_val_table(audio_csv, split_csv):
    df_audio = pd.read_csv(audio_csv)
    df_split = pd.read_csv(split_csv)[["video_id", "split"]]

    df = df_audio.merge(df_split, on="video_id", how="inner")
    df = df[df["split"] == "val"].copy()
    if df.empty:
        raise ValueError("No validation rows found after joining audio_features.csv with video_split.csv.")

    if "label" not in df.columns:
        raise ValueError("Expected a 'label' column in audio features data.")

    feature_cols = [c for c in df.columns if c.startswith("mfcc_")]
    if not feature_cols:
        raise ValueError("No MFCC feature columns found. Expected columns like mfcc_0 ... mfcc_19.")

    X_val = df[feature_cols].values.astype(np.float32)
    y_val = df["label"].astype(int).values

    return df, X_val, y_val, feature_cols


def evaluate(args):
    _, X_val, y_val, feature_cols = load_val_table(args.audio_csv, args.split_csv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AudioMLP(input_dim=len(feature_cols)).to(device)
    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        xb = torch.tensor(X_val, dtype=torch.float32).to(device)
        logits = model(xb).cpu().numpy()

    probs = 1.0 / (1.0 + np.exp(-logits))
    y_pred = (probs >= args.threshold).astype(int)

    metrics = compute_metrics(y_val, y_pred)
    metrics["threshold"] = float(args.threshold)
    metrics["n_val"] = int(len(y_val))

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(args.out_csv, index=False)

    print("=== Audio Validation Metrics ===")
    print(f"n_val: {metrics['n_val']}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall/Sensitivity: {metrics['recall']:.3f}")
    print(f"Specificity: {metrics['specificity']:.3f}")
    print(f"F1: {metrics['f1']:.3f}")
    print(f"Confusion (tn, fp, fn, tp): {metrics['tn']}, {metrics['fp']}, {metrics['fn']}, {metrics['tp']}")
    print(f"Saved JSON: {args.out_json}")
    print(f"Saved CSV:  {args.out_csv}")


def build_parser():
    base = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Evaluate the audio-only MFCC MLP model on the validation split.")
    parser.add_argument("--audio-csv", default=os.path.join(base, "audio_features.csv"))
    parser.add_argument("--split-csv", default=os.path.join(base, "video_split.csv"))
    parser.add_argument("--model-path", default=os.path.join(base, "models", "best_audio_mfcc_mlp.pth"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out-json", default=os.path.join(base, "results", "audio_val_metrics.json"))
    parser.add_argument("--out-csv", default=os.path.join(base, "results", "audio_val_metrics.csv"))
    return parser


if __name__ == "__main__":
    evaluate(build_parser().parse_args())
