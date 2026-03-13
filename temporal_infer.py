import argparse
import json
import os
import re

from PIL import Image
import torch
from torchvision import transforms

from download_video import download
from scene_split import split_video
from train_model import ResNet18Backbone, TemporalGRUClassifier


def natural_frame_key(path):
    base = os.path.basename(path)
    nums = re.findall(r"\d+", base)
    if nums:
        return int(nums[-1])
    return 10**12


def sample_indices(n_frames, seq_len):
    if n_frames <= 0:
        return []
    if n_frames >= seq_len:
        idxs = torch.linspace(0, n_frames - 1, steps=seq_len).round().long().tolist()
        return idxs
    idxs = list(range(n_frames))
    idxs.extend([n_frames - 1] * (seq_len - n_frames))
    return idxs


def ensure_frames(video_id, temp_dir, allow_download):
    ad_dir = os.path.join(temp_dir, video_id)
    os.makedirs(ad_dir, exist_ok=True)
    frame_paths = sorted(
        [
            os.path.join(ad_dir, f)
            for f in os.listdir(ad_dir)
            if f.lower().startswith("adframe_") and f.lower().endswith(".png")
        ],
        key=natural_frame_key,
    )
    if frame_paths:
        return ad_dir, frame_paths

    mp4_path = os.path.join(ad_dir, f"{video_id}.mp4")
    if not os.path.exists(mp4_path):
        if not allow_download:
            raise FileNotFoundError(
                f"No frames or mp4 found for {video_id} in {ad_dir}. "
                "Run without --no-download or place the mp4 locally."
            )
        print(f"[INFO] Downloading video {video_id} ...")
        download(video_id, filepath=ad_dir)

    print(f"[INFO] Splitting video into frames for {video_id} ...")
    split_video(video_id, platform="youtube", video_file_path=ad_dir)

    frame_paths = sorted(
        [
            os.path.join(ad_dir, f)
            for f in os.listdir(ad_dir)
            if f.lower().startswith("adframe_") and f.lower().endswith(".png")
        ],
        key=natural_frame_key,
    )
    if not frame_paths:
        raise RuntimeError(f"No adFrame_*.png frames found for {video_id} in {ad_dir}.")
    return ad_dir, frame_paths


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


def build_input_tensor(frame_paths, seq_len):
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    idxs = sample_indices(len(frame_paths), seq_len)
    frames = []
    for i in idxs:
        img = Image.open(frame_paths[i]).convert("RGB")
        frames.append(tfm(img))
    x = torch.stack(frames, dim=0).unsqueeze(0)  # (1, T, C, H, W)
    return x


def main(args):
    ad_dir, frame_paths = ensure_frames(args.video_id, args.temp_dir, allow_download=not args.no_download)
    x = build_input_tensor(frame_paths, seq_len=args.seq_len)
    model, device = load_model(
        model_path=args.model_path,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )

    with torch.no_grad():
        logits = model(x.to(device))
        prob = torch.sigmoid(logits).item()
    pred = int(prob >= args.threshold)

    result = {
        "video_id": args.video_id,
        "threshold": float(args.threshold),
        "pred_label": pred,
        "pred_prob_child_theme": float(prob),
        "n_frames_found": int(len(frame_paths)),
        "seq_len_used": int(args.seq_len),
        "model_path": args.model_path,
        "frames_dir": ad_dir,
    }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("=== Temporal Inference Result ===")
    print(f"video_id: {result['video_id']}")
    print(f"pred_label: {result['pred_label']}")
    print(f"pred_prob_child_theme: {result['pred_prob_child_theme']:.4f}")
    print(f"n_frames_found: {result['n_frames_found']}")
    print(f"Saved JSON: {args.out_json}")


def build_parser():
    base = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Run temporal GRU inference on one video_id.")
    parser.add_argument("video_id", help="YouTube video ID")
    parser.add_argument("--temp-dir", default=os.path.join(base, "temp_data"))
    parser.add_argument("--model-path", default=os.path.join(base, "models", "best_resnet18_child_themes.pth"))
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--no-download", action="store_true", help="Do not download if local files are missing.")
    parser.add_argument("--out-json", default=os.path.join(base, "results", "temporal_infer_result.json"))
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
