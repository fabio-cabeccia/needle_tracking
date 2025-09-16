import csv
import numpy as np
import cv2
import glob
import ast
import json
import random
import os
import shutil

from tqdm import tqdm
from numpy.linalg import inv

# --- load stereo transforms from NPZ ------------------------------------------
npz = np.load("camera_calibrations/straight_35mm.npz")
T_FL = npz["T_FL"]  # 4×4
T_FR = npz["T_FR"]  # 4×4
T_WF = npz["T_WF"]  # 4×4
T_WL = T_WF.dot(T_FL)
# right camera to world frame
T_WR = T_WF.dot(T_FR)
# right camera to left camera
T_LR = inv(T_FL).dot(T_FR)
# ambf to opencv convention
F = np.array([[0, 1, 0, 0], [0, 0, -1, 0], [-1, 0, 0, 0], [0, 0, 0, 1]])
# Right camera: derive the projection matrix from the calibrated relative transform. Note that since Left camera is considered the origin,
# we want to invert T_LR, so that it becomes T_RL, i.e. left -> right mapping.
T_RL_CV2 = F.dot(inv(T_LR)).dot(inv(F))

# --- load camera intrinsics / rectification ----------------------------------
# Calculate opencv camera intrinsics
fvg = 1.2 #1.2
width = 1920
height = 1080
f = height / (2 * np.tan(fvg / 2))

K = np.zeros((3, 3))
K[0, 0] = f
K[1, 1] = f
K[0, 2] = width / 2
K[1, 2] = height / 2
K[2, 2] = 1.0
dist_C = None

# Left camera (reference): projection matrix P_left = K [I | 0]
P_left = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
# Right camera: projection matrix P_right = K [R | t], defined w.r.t. left camera
P_right = K @ T_RL_CV2[:3, :]

# --- precompute needle‐local keypoints ----------------------------------------
eps    = np.deg2rad(-10)
eps_end = np.deg2rad(-8)
delta = 0.0009
theta  = np.linspace(np.pi/3, np.pi, num=10).reshape(-1,1)
radius = 0.01018
kps3d_local = np.hstack([
    radius * np.cos(theta)  ,
    radius * np.sin(theta),
    np.zeros_like(theta)
])
kps3d_local_h = np.hstack((kps3d_local, np.ones((kps3d_local.shape[0], 1)))).T

# --- helper to parse one CSV row into a 4×4 matrix -----------------------------
def mat4_from_row(row):
    # row could be a single "[...]" string or a list of 16 strings
    if len(row) == 1 and row[0].startswith('['):
        flat = ast.literal_eval(row[0])
    else:
        flat = [float(x) for x in row]
    return np.array(flat, dtype=float).reshape(4, 4)

# --- 1) Read the entire CSV into memory (just once) ---------------------------
all_rows = []
with open("dataset/dynamic/dist_35mm/recordings/needle_poses.csv", newline="") as f:
    reader = csv.reader(f)
    header = next(reader)
    for row in reader:
        all_rows.append(row)

N = len(all_rows)

# --- 2) Pre-allocate a NumPy array for all transforms and timestamps -----------
Ts = np.zeros((N, 4, 4), dtype=float)
timestamps = np.zeros(N, dtype=float)
frames_idx  = np.zeros(N, dtype=int)

for i, row in enumerate(all_rows):
    frames_idx[i]  = int(row[0])
    timestamps[i]  = float(row[1])
    Ts[i] = mat4_from_row(row[2:18])

# --- get sorted lists of image paths -----------------------------------------
left_paths  = sorted(glob.glob("dataset/dynamic/dist_35mm/frames/left/*.jpg"))
right_paths = sorted(glob.glob("dataset/dynamic/dist_35mm/frames/right/*.jpg"))

assert len(left_paths) == len(right_paths), "Must have same # left/right images"
N = len(left_paths)

assert N == len(left_paths) == len(right_paths), "Mismatch lengths!"
projections = []
for idx in tqdm(range(N), desc="Projecting keypoints", unit="pose"):
        # --- load the paired images for this row ------------------------------
        left_frame  = left_paths[idx]
        right_frame = right_paths[idx]
        # -------------------------------------------------------------------------
        # 1. Compute Camera and Needle Transformations
        # -------------------------------------------------------------------------
        # existing transforms: T_FL, T_FR, T_WF, T_LR, F
        # needle pose in world coordinate system
        T_WN      = Ts[idx]
        # needle pose in left camera system
        T_LN = inv(T_WL).dot(T_WN)
        # needle pose in right camera system defined w.r.t. left camera
        # T_RN = inv(T_LR).dot(T_LN)
        # needle pose in left camera system expressed in opencv convention. Only used to project ground
        # truth points
        T_LN_CV2 = F.dot(T_LN)
        # -------------------------------------------------------------------------
        # 4. Project points into the images (Simulation Ground Truth)
        # -------------------------------------------------------------------------
        # convert the points to the left camera coordinate system. 
        kps3d_left_h = T_LN_CV2 @ kps3d_local_h
        kps3d_left = (kps3d_left_h[:3, :] / kps3d_left_h[3, :]).T  # shape: (N, 3)
        
        # project kps into the two camera frames
        # left (origin)
        rvec_l, _ = cv2.Rodrigues(np.eye(3))
        tvec_l = np.zeros((3, 1))
        kps2d_l, _ = cv2.projectPoints(
            kps3d_left,
            rvec_l,
            tvec_l,
            K,
            dist_C if dist_C is not None else np.float32([0, 0, 0, 0, 0]),
        )
        # right
        rvec_r, _ = cv2.Rodrigues(T_RL_CV2[:3, :3])
        tvec_r = T_RL_CV2[:3, 3].reshape(3,1)
        kps2d_r, _ = cv2.projectPoints(
            kps3d_left,
            rvec_r,
            tvec_r,
            K,
            dist_C if dist_C is not None else np.float32([0, 0, 0, 0, 0]),
        )

        projections.append({
            'left_img': left_frame,
            'right_img': right_frame,
            "frame": frames_idx[idx],
            "ts": timestamps[idx],
            "kps2d_left":  kps2d_l.reshape(-1,2),
            "kps2d_right": kps2d_r.reshape(-1,2),
            "gt_pose": T_LN_CV2,
            "kps_3d": kps3d_left.reshape(-1, 3)
        })
        del left_frame, right_frame

def np_serializer(obj):
    """
    JSON serializer for objects not serializable by default json code
    (namely NumPy arrays and scalars).
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(f"Type {type(obj)} not serializable")

# --- save ground truths ---
with open("dataset/dynamic/dist_35mm/dataset_dynamic.json", "w") as f:
    json.dump(projections, f, default=np_serializer, indent=2)

# --- extract n random frames for dlc training ---
# shuffle and split
# random.seed(42)
# indices = list(range(len(projections)))
# random.shuffle(indices)

# train_idx = indices[:2500]
# val_idx   = indices[100:150]  

# train_samples = [projections[i] for i in train_idx]
# # val_samples   = [projections[i] for i in val_idx]
# left_paths = []
# right_paths = []
# # fields DeepLabCut needs
# def prune_for_dlc(sample, train=True):
#     if train:
#         left_paths.append(sample["left_img"])
#         right_paths.append(sample["right_img"])

#     return {
#         "left_img":   sample["left_img"],
#         "right_img":  sample["right_img"],
#         "kps2d_left":  sample["kps2d_left"],
#         "kps2d_right": sample["kps2d_right"],
#     }
    
# train_dlc = [prune_for_dlc(s, True) for s in train_samples]
# # val_dlc   = [prune_for_dlc(s, False) for s in val_samples]

# with open("dlc_train_noisy.json", "w") as f:
#     json.dump(train_dlc, f, default=np_serializer, indent=2)

# # with open("dlc_val_noisy.json", "w") as f:
# #     json.dump(val_dlc, f, default=np_serializer, indent=2)

# print(f"Wrote {len(train_dlc)} training samples.")


# def copy_images_to_subfolders(left_paths, right_paths, output_dir):
#     """
#     Copy left images into output_dir/left and right images into output_dir/right.
#     """
#     left_dir = os.path.join(output_dir, 'left')
#     right_dir = os.path.join(output_dir, 'right')
#     os.makedirs(left_dir, exist_ok=True)
#     os.makedirs(right_dir, exist_ok=True)

#     for src in left_paths:
#         if not os.path.isfile(src):
#             print(f"Warning: source file not found: {src}")
#             continue
#         dst = os.path.join(left_dir, os.path.basename(src))
#         shutil.copy2(src, dst)
#         print(f"Copied left {src} -> {dst}")

#     for src in right_paths:
#         if not os.path.isfile(src):
#             print(f"Warning: source file not found: {src}")
#             continue
#         dst = os.path.join(right_dir, os.path.basename(src))
#         shutil.copy2(src, dst)
#         print(f"Copied right {src} -> {dst}")

# copy_images_to_subfolders(left_paths, right_paths, 'dlc_data_noisy')