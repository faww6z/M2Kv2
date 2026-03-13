

# External Dependencies
import cv2
import scenedetect

#----- Standard Library -----
import os
import traceback

# Module code
def split_video(ad_id, platform, video_file_path=None):
    try:
        #Check for and save temp dir
        if platform == "youtube":
            if not video_file_path:
                folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                temp_dir = os.path.join(folder, f"temp/{ad_id}")
                if not os.path.exists(temp_dir):
                    os.makedirs(temp_dir)
                video_path = os.path.join(temp_dir, f"{ad_id}.mp4")
            else:
                temp_dir = video_file_path
                video_path = os.path.join(temp_dir, f"{ad_id}.mp4")

        elif platform == "tiktok":
            temp_dir = os.path.join(os.getcwd(), f"temp/{ad_id}")
            if not os.path.exists(temp_dir):
                os.makedirs(temp_dir)
            video_path = video_file_path
        
        # Split videos into scenes
        scenes = scenedetect.detect(video_path, scenedetect.ContentDetector())

        # Create list of frame numbers
        #Instantiate list
        frames_2_grab = []

        #Iterate over scenes
        first_scene = True
        for scene in scenes:
            #Collect first frame from scene
            if first_scene == True:
                first_frame = scene[0].frame_num
                first_scene = False
            else:
                first_frame = scene[0].frame_num + 1

            #Collect other frames
            last_frame = scene[1].frame_num - 1
            mid_frame = int((last_frame - first_frame) / 2) + first_frame

            #Append frames to list, if the scene is longer than 5 frames
            if last_frame - first_frame > 5: #NOTE: This avoids instances in final scenes where the first frame is past the end of the video
                frames_2_grab.extend([first_frame, mid_frame, last_frame])

        # Save the frames as images
        #Open the video object with cv2
        if platform == "youtube":
            video_object = cv2.VideoCapture(video_path)
        elif platform == "tiktok":
            video_object = cv2.VideoCapture(video_file_path)

        #Save each frame to temp dir
        if scenes ==[]:
            frames_2_grab = [0, int(video_object.get(cv2.CAP_PROP_FRAME_COUNT) / 2), int(video_object.get(cv2.CAP_PROP_FRAME_COUNT) - 1)]

        if platform == "tiktok":
            # Create a caption, cropped frame, and full frame directory in the temp directory
            caption_dir = os.path.join(temp_dir, "caption")
            cropped_frame_dir = os.path.join(temp_dir, "cropped_frame")
            full_frame_dir = os.path.join(temp_dir, "full_frame")
            if not os.path.exists(caption_dir):
                os.makedirs(caption_dir)
            if not os.path.exists(cropped_frame_dir):
                os.makedirs(cropped_frame_dir)
            if not os.path.exists(full_frame_dir):
                os.makedirs(full_frame_dir)
            # Fill the directories with the frames
            for frame_num in frames_2_grab:
                if frame_num == 0:
                    caption_path = os.path.join(caption_dir, f"caption.png")
                    video_object.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                cropped_frame_path = os.path.join(cropped_frame_dir, f"no_caption_adFrame_{frame_num}.png")
                frame_path = os.path.join(full_frame_dir, f"adFrame_{frame_num}.png")
                video_object.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = video_object.read()
                if ret and frame_num == 0:
                    caption_path = os.path.join(caption_dir, f"caption.png")
                    height = frame.shape[0]
                    cropped_frame = frame[int(height*1/10):int(height * 2/3), :]
                    cv2.imwrite(cropped_frame_path, cropped_frame)
                    cv2.imwrite(frame_path, frame)
                    cv2.imwrite(caption_path, frame[int(height * 3/5):, :])
                elif ret:
                    #frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    height = frame.shape[0]
                    cropped_frame = frame[int(height*1/10):int(height * 2/3), :]
                    cv2.imwrite(cropped_frame_path, cropped_frame)
                    cv2.imwrite(frame_path, frame)
                else:
                    traceback.print_exc()
                    raise Exception("Frame could not be opened")
            return caption_dir, cropped_frame_dir, full_frame_dir

        elif platform == "youtube":
            for frame_num in frames_2_grab:
                frame_path = os.path.join(temp_dir, f"adFrame_{frame_num}.png")
                video_object.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = video_object.read()
                if ret:
                    #frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    cv2.imwrite(frame_path, frame)
                else:
                    traceback.print_exc()
                    raise Exception("Frame could not be opened")

    except Exception as e:
        print(f"An error has occurred: \n {e}")
        raise Exception(f"SCENE SPLIT ERROR | {e}")

# Testing
if __name__ == "__main__":
    ad_id = input("Please input the video ID for the ad you'd like to split: ")
    split_video(ad_id, "youtube", filepath=None)