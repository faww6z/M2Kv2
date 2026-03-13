import os
import subprocess
import pandas as pd
import librosa
import numpy as np
# Base paths
BASE_DIR = os.path.dirname(__file__)
TEMP_DIR = os.path.join(BASE_DIR, "temp_data")
SPLIT_CSV = os.path.join(BASE_DIR, "video_split.csv")


def extract_audio_for_all():
    if not os.path.exists(SPLIT_CSV):
        raise FileNotFoundError(f"Could not find {SPLIT_CSV}. "
                                f"Run build_dataset.py first.")

    df = pd.read_csv(SPLIT_CSV)

    print(f"Found {len(df)} video rows in {SPLIT_CSV}")

    for _, row in df.iterrows():
        youtube_id = row["video_id"]
        video_dir = os.path.join(TEMP_DIR, youtube_id)
        video_path = os.path.join(video_dir, f"{youtube_id}.mp4")
        audio_path = os.path.join(video_dir, f"{youtube_id}.wav")

        # If the video doesn't exist, skip
        if not os.path.exists(video_path):
            print(f"[SKIP] No video found for {youtube_id} at {video_path}")
            continue

        # If audio already exists, skip
        if os.path.exists(audio_path):
            print(f"[SKIP] Audio already exists for {youtube_id}")
            continue

        os.makedirs(video_dir, exist_ok=True)

        # ffmpeg command: extract audio to wav
        cmd = [
            "ffmpeg",
            "-y",           # overwrite output if exists
            "-i", video_path,
            "-vn",          # no video
            "-acodec", "pcm_s16le",
            audio_path,
        ]

        print(f"[INFO] Extracting audio for {youtube_id}")
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            print(f"[OK] Audio saved to {audio_path}")
        except subprocess.CalledProcessError as e:
            print(f"[ERR] ffmpeg failed for {youtube_id}: {e}")




OUT_CSV = os.path.join(BASE_DIR, "audio_features.csv")


def build_mfcc_table():
    df_split = pd.read_csv(SPLIT_CSV)

    LABEL_COL = "label"

    rows = []

    for _, row in df_split.iterrows():
        youtube_id = row["video_id"]
        label = row[LABEL_COL]

        audio_path = os.path.join(TEMP_DIR, youtube_id, f"{youtube_id}.wav")

        if not os.path.exists(audio_path):
            print(f"[WARN] No audio for {youtube_id}, skipping.")
            continue

        try:
            # Load audio
            y, sr = librosa.load(audio_path, sr=None)

            # Compute MFCCs
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)  # (20, T)
            mfcc_mean = mfcc.mean(axis=1)  # compress to 20 features

        except Exception as e:
            print(f"[ERR] MFCC extraction failed for {youtube_id}: {e}")
            continue

        # build row
        row_dict = {"video_id": youtube_id, "label": label}
        for i, v in enumerate(mfcc_mean):
            row_dict[f"mfcc_{i}"] = v

        rows.append(row_dict)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_CSV, index=False)

    print(f"[OK] Saved MFCC features for {len(df_out)} videos to {OUT_CSV}")


if __name__ == "__main__":
    extract_audio_for_all()
    build_mfcc_table()
