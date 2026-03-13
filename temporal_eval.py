import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from train_model import AdsSequenceDataset, ResNet18Backbone, TemporalGRUClassifier, compute_binary_metrics


def build_val_loader(frames_csv, split_csv, seq_len, batch_size):
    frames_df = pd.read_csv(frames_csv)
    split_df = pd.read_csv(split_csv)[["video_id", "split"]]
    frames_df = frames_df.merge(split_df, on="video_id", how="inner")

    val_df = frames_df[frames_df["split"] == "val"].copy()
    if val_df.empty:
        raise ValueError("No validation rows found after joining frames_child_theme.csv with video_split.csv.")

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    val_dataset = AdsSequenceDataset(val_df, seq_len=seq_len, transform=val_transform)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return val_loader, len(val_dataset)


def load_model(model_path, hidden_size=256, num_layers=1, dropout=0.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = ResNet18Backbone(weights=None)
    model = TemporalGRUClassifier(
        backbone=backbone,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, device


def evaluate(args):
    val_loader, n_val_ads = build_val_loader(
        frames_csv=args.frames_csv,
        split_csv=args.split_csv,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
    )
    model, device = load_model(
        model_path=args.model_path,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for frames, labels in val_loader:
            frames = frames.to(device)
            logits = model(frames)
            probs = torch.sigmoid(logits).cpu().numpy().flatten().tolist()
            labs = labels.numpy().flatten().tolist()
            all_probs.extend(probs)
            all_labels.extend([int(x) for x in labs])

    metrics = compute_binary_metrics(all_labels, all_probs, threshold=args.threshold)
    metrics = {
        k: (v.item() if isinstance(v, np.generic) else v)
        for k, v in metrics.items()
    }
    metrics["n_val_ads"] = int(n_val_ads)
    metrics["threshold"] = float(args.threshold)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    pd.DataFrame([metrics]).to_csv(args.out_csv, index=False)

    print("=== Temporal Validation Metrics ===")
    print(f"n_val_ads: {metrics['n_val_ads']}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall/Sensitivity: {metrics['recall']:.3f}")
    print(f"Specificity: {metrics['specificity']:.3f}")
    print(f"F1: {metrics['f1']:.3f}")
    print(
        "Confusion (tn, fp, fn, tp): "
        f"{int(metrics['tn'])}, {int(metrics['fp'])}, {int(metrics['fn'])}, {int(metrics['tp'])}"
    )
    print(f"Saved JSON: {args.out_json}")
    print(f"Saved CSV:  {args.out_csv}")


def build_parser():
    base = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Evaluate temporal GRU model on validation split.")
    parser.add_argument("--frames-csv", default=os.path.join(base, "frames_child_theme.csv"))
    parser.add_argument("--split-csv", default=os.path.join(base, "video_split.csv"))
    parser.add_argument("--model-path", default=os.path.join(base, "models", "best_resnet18_child_themes.pth"))
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--out-json", default=os.path.join(base, "results", "temporal_val_metrics.json"))
    parser.add_argument("--out-csv", default=os.path.join(base, "results", "temporal_val_metrics.csv"))
    return parser


if __name__ == "__main__":
    evaluate(build_parser().parse_args())
