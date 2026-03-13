from pytubefix import YouTube
import os

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

def download(ad_id, filepath=None):
    link = "https://youtube.com/watch?v=" + ad_id
    youtubeObject = YouTube(link)
    youtubeObject = youtubeObject.streams.get_highest_resolution()
    try:
        if not filepath:
            #Check for and save temp dir
            folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            temp_dir = os.path.join(folder, f"temp_data/{ad_id}")
            if not os.path.exists(temp_dir):
                os.makedirs(temp_dir)
            else:
                raise Exception("Directory already exists, this ad is currently being processed.")
            #download video to temp dir
            youtubeObject.download(filename=f"{temp_dir}/{ad_id}.mp4")
        else:
            youtubeObject.download(filename=f"{ad_id}.mp4", output_path=filepath)
    except Exception as e:
        raise Exception(f"Could not download video: {e}")

if __name__ == "__main__":
    try:
        ad_id = input("Please input the video ID for the ad you'd like to download: ")
        download(ad_id)
    except Exception as e:
        print(e)