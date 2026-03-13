import argparse
import json
import os
import subprocess

import librosa
import numpy as np
import torch

from download_video import download
from train_audio_model import AudioMLP


def ensure_video_file(video_id, temp_dir, allow_download):
    video_dir = os.path.join(temp_dir, video_id)
    os.makedirs(video_dir, exist_ok=True)
    mp4_path = os.path.join(video_dir, f"{video_id}.mp4")

    if os.path.exists(mp4_path):
        return mp4_path

    if not allow_download:
        raise FileNotFoundError(
            f"Video not found locally at {mp4_path}. "
            "Run without --no-download or place the mp4 in temp_data/<video_id>/."
        )

    print(f"[INFO] Downloading video {video_id} ...")
    download(video_id, filepath=video_dir)

    if not os.path.exists(mp4_path):
        raise FileNotFoundError(f"Download finished but mp4 was not found at {mp4_path}.")
    return mp4_path


def ensure_audio_file(video_id, mp4_path):
    wav_path = os.path.splitext(mp4_path)[0] + ".wav"
    if os.path.exists(wav_path):
        return wav_path

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        mp4_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        wav_path,
    ]
    print(f"[INFO] Extracting audio with ffmpeg for {video_id} ...")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    if not os.path.exists(wav_path):
        raise FileNotFoundError(f"Audio extraction did not produce wav at {wav_path}.")
    return wav_path


def compute_mfcc_vector(wav_path, n_mfcc=20):
    y, sr = librosa.load(wav_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return mfcc.mean(axis=1).astype(np.float32)


def predict_from_mfcc(mfcc_vec, model_path, threshold):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AudioMLP(input_dim=len(mfcc_vec)).to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        x = torch.from_numpy(mfcc_vec).unsqueeze(0).to(device)
        logit = model(x).item()
        prob = 1.0 / (1.0 + np.exp(-logit))

    pred = int(prob >= threshold)
    return float(prob), pred


def main(args):
    mp4_path = ensure_video_file(args.video_id, args.temp_dir, allow_download=not args.no_download)
    wav_path = ensure_audio_file(args.video_id, mp4_path)
    mfcc_vec = compute_mfcc_vector(wav_path, n_mfcc=args.n_mfcc)

    prob, pred = predict_from_mfcc(mfcc_vec, args.model_path, args.threshold)

    result = {
        "video_id": args.video_id,
        "threshold": float(args.threshold),
        "pred_label": int(pred),
        "pred_prob_child_theme": float(prob),
        "model_path": args.model_path,
        "mp4_path": mp4_path,
        "wav_path": wav_path,
    }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("=== Audio Inference Result ===")
    print(f"video_id: {result['video_id']}")
    print(f"pred_label: {result['pred_label']}")
    print(f"pred_prob_child_theme: {result['pred_prob_child_theme']:.4f}")
    print(f"Saved JSON: {args.out_json}")


def build_parser():
    base = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Run audio-only inference on one video_id.")
    parser.add_argument("video_id", help="YouTube video ID")
    parser.add_argument("--temp-dir", default=os.path.join(base, "temp_data"))
    parser.add_argument("--model-path", default=os.path.join(base, "models", "best_audio_mfcc_mlp.pth"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--n-mfcc", type=int, default=20)
    parser.add_argument("--no-download", action="store_true", help="Do not download; require local mp4 to exist.")
    parser.add_argument("--out-json", default=os.path.join(base, "results", "audio_infer_result.json"))
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
