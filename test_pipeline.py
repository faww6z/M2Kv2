import os
import pandas as pd

from download_video import download
from scene_split import split_video


def get_here():
    # Folder containing this file (m2k_child_themes)
    return os.path.dirname(os.path.abspath(__file__))


def get_sample_ad_ids(n=3):
    """
    Grab a small sample of YouTube IDs from the labeled data.
    """
    here = get_here()
    labels_path = os.path.join(here, "Labeled Data.xlsx")

    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Could not find Labeled Data.xlsx at {labels_path}")

    print(f"Using labels file at: {labels_path}")
    df = pd.read_excel(labels_path, sheet_name="Manually Labeled Instances")

    # Only rows with a child-theme label
    df = df[df["Child themes/visual design"].notna()]

    sample = df.sample(n=min(n, len(df)), random_state=42)["YouTube ID"].tolist()
    return sample


def process_ad(ad_id):
    """
    For a single ad_id:
    - Download the video into m2k_child_themes/temp_data/<ad_id>/
    - Split it into scenes and save frames in the same folder
    """
    print(f"\n=== Processing ad: {ad_id} ===")

    here = get_here()
    temp_root = os.path.join(here, "temp_data")
    os.makedirs(temp_root, exist_ok=True)

    ad_dir = os.path.join(temp_root, ad_id)
    os.makedirs(ad_dir, exist_ok=True)

    # 1. Download video explicitly into this folder
    try:
        print(f"Downloading {ad_id} to {ad_dir} ...")
        download(ad_id, filepath=ad_dir)  # uses output_path=ad_dir, filename=<ad_id>.mp4
        print(f"Downloaded video for {ad_id}")
    except Exception as e:
        print(f"[WARN] Could not download {ad_id}: {e}")

    # Check that the mp4 is actually there
    video_path = os.path.join(ad_dir, f"{ad_id}.mp4")
    if not os.path.exists(video_path):
        print(f"[ERROR] Expected video at {video_path} but it does not exist.")
        return

    print(f"Confirmed video exists at: {video_path}")

    # 2. Split into scenes & frames, pointing split_video at the correct directory
    try:
        print(f"Calling split_video with video_file_path={ad_dir}")
        split_video(ad_id, platform="youtube", video_file_path=ad_dir)
        print(f"Scene split complete for {ad_id}")
    except Exception as e:
        print(f"[ERROR] Could not split video for {ad_id}: {e}")
        return

    # 3. Show some frame files in that folder
    frame_files = [
        f for f in os.listdir(ad_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    if not frame_files:
        print("[WARN] No frame images found in ad directory.")
    else:
        frame_files.sort()
        print("Sample frames:")
        for fname in frame_files[:5]:
            print("  ", fname)

    print(f"All files for {ad_id} are under: {ad_dir}")


def main():
    ad_ids = get_sample_ad_ids(n=3)
    print("Sample YouTube IDs:", ad_ids)

    for ad_id in ad_ids:
        process_ad(ad_id)


if __name__ == "__main__":
    main()
