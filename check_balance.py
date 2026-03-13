import pandas as pd

frames_df = pd.read_csv("frames_child_theme.csv")
split_df = pd.read_csv("video_split.csv")

frames_df = frames_df.merge(
    split_df[["video_id", "split"]],
    on="video_id",
    how="inner"
)

train_df = frames_df[frames_df["split"] == "train"]
train_ads = train_df.groupby("video_id")["label"].first()



print(train_ads.value_counts())