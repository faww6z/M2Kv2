import os
import pandas as pd

from download_video import download
from scene_split import split_video


def get_root():
    return os.path.dirname(os.path.abspath(__file__))


def load_labels():
    """Load label file and return a dataframe with video_id + label."""
    root = get_root()
    labels_path = os.path.join(root, "Labeled Data.xlsx")

    if not os.path.exists(labels_path):
        raise FileNotFoundError("Could not find Labeled Data.xlsx in project folder.")

    df = pd.read_excel(labels_path, sheet_name="Manually Labeled Instances")

    # Only keep rows with our target label
    df = df[df["Child themes/visual design"].notna()]

    # Clean
    df = df[["YouTube ID", "Child themes/visual design"]]
    df = df.rename(columns={
        "YouTube ID": "video_id",
        "Child themes/visual design": "label"
    })

    # Convert label True/False → 1/0
    df["label"] = df["label"].astype(int)

    return df


def ensure_video_processed(video_id):
    """Download + split frames for a single video."""
    root = get_root()
    ad_dir = os.path.join(root, "temp_data", video_id)
    os.makedirs(ad_dir, exist_ok=True)

    # Download into this dir
    try:
        download(video_id, filepath=ad_dir)
    except Exception as e:
        print(f"[WARN] Could not download {video_id}: {e}")

    mp4_path = os.path.join(ad_dir, f"{video_id}.mp4")
    if not os.path.exists(mp4_path):
        print(f"[ERROR] No mp4 found for {video_id} at {mp4_path}")
        return False

    # Split scenes into frames
    try:
        split_video(video_id, platform="youtube", video_file_path=ad_dir)
    except Exception as e:
        print(f"[ERROR] Cannot split video {video_id}: {e}")
        return False

    return True


def build_frame_csv():
    """Process all videos and build a frame-level dataset CSV."""
    root = get_root()
    df_labels = load_labels()

    all_rows = []

    for idx, row in df_labels.iterrows():
        video_id = row["video_id"]
        label = row["label"]

        print(f"\n=== Processing {video_id} ===")

        ok = ensure_video_processed(video_id)
        if not ok:
            print(f"[SKIP] {video_id} failed processing.")
            continue

        # Collect frame paths
        ad_dir = os.path.join(root, "temp_data", video_id)

        frames = [
            f for f in os.listdir(ad_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        if not frames:
            print(f"[WARN] No frames found for {video_id}")
            continue

        # Save each frame as a row
        for f in frames:
            full_path = os.path.join(ad_dir, f)
            all_rows.append((video_id, full_path, label))

    # Save CSV
    out_df = pd.DataFrame(all_rows, columns=["video_id", "frame_path", "label"])
    out_path = os.path.join(root, "frames_child_theme.csv")
    out_df.to_csv(out_path, index=False)

    print(f"\nSaved dataset to {out_path}")
    print(f"Total frames: {len(out_df)}")


def create_train_val_split():
    """Split dataset by video_id into 80% / 20% train/val."""
    root = get_root()
    labels = load_labels()

    # Shuffle
    labels = labels.sample(frac=1, random_state=42)

    # 80/20 split by video
    cutoff = int(0.8 * len(labels))
    train_ids = labels.iloc[:cutoff]["video_id"].tolist()
    val_ids = labels.iloc[cutoff:]["video_id"].tolist()

    split_df = pd.DataFrame({
        "video_id": labels["video_id"],
        "label": labels["label"],
        "split": ["train" if vid in train_ids else "val" for vid in labels["video_id"]]
    })

    out_path = os.path.join(root, "video_split.csv")
    split_df.to_csv(out_path, index=False)
    print(f"\nSaved train/val split to {out_path}")
    print(f"Train videos: {len(train_ids)}, Val videos: {len(val_ids)}")


if __name__ == "__main__":
    build_frame_csv()
    create_train_val_split()
