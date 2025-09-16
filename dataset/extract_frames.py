import os, cv2, sys
import numpy as np
import glob
import cv2, sys
import numpy as np
import glob
import pdb
from PIL import Image
from tqdm import tqdm

def video_to_frames(video_filename, SAVE_PATH):
    source_video = cv2.VideoCapture(video_filename)
    n_frames = source_video.get(cv2.CAP_PROP_FRAME_COUNT)
    i = 0
    while i <= n_frames:
        ret, frame = source_video.read()
        if ret:
            cv2.imwrite(SAVE_PATH + "frame_" + str(i) + ".jpg", frame)
        else:
            i += 1
            continue

        i += 1

def video_to_frames_tqdm(video_filename, save_path):
    """
    Extract every frame from `video_filename` into `save_path`,
    showing a tqdm progress bar.
    """
    os.makedirs(save_path, exist_ok=True)
    cap = cv2.VideoCapture(video_filename)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for i in tqdm(range(total), desc="Extracting frames", unit="frame"):
        ret, frame = cap.read()
        if not ret:
            # stop early if no more frames
            break

        # zero-pad the index for nicer sorting
        filename = os.path.join(save_path, f"frame_{i:06d}.jpg")
        cv2.imwrite(filename, frame)

    cap.release()


SAVE_PATH_RIGHT = 'dataset/dynamic/dist_35mm/frames/right/'
SAVE_PATH_LEFT = 'dataset/dynamic/dist_35mm/frames/left/'


if not os.path.exists(SAVE_PATH_RIGHT):
    os.makedirs(SAVE_PATH_RIGHT, exist_ok=True)

if not os.path.exists(SAVE_PATH_LEFT):
    os.makedirs(SAVE_PATH_LEFT, exist_ok=True)

filename_right = 'dataset/dynamic/dist_35mm/recordings/right.mp4'
filename_left = 'dataset/dynamic/dist_35mm/recordings/left.mp4'

video_to_frames_tqdm(filename_left, SAVE_PATH_LEFT)
video_to_frames_tqdm(filename_right, SAVE_PATH_RIGHT)

