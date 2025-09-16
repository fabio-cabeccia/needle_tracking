import gtsam
import numpy as np
import cv2
import quaternion as qt
import json
import pandas as pd
import time 
import matplotlib.pyplot as plt
# import pyceres 
# import pycolmap
# import pycolmap.cost_functions

# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------

def mean_rotation_chordal(R1, R2):
    quat1 = qt.from_rotation_matrix(R1)
    quat2 = qt.from_rotation_matrix(R2)
    quats = np.array([quat1, quat2])

    quat_avg = qt.mean_rotor_in_chordal_metric(quats)
    return qt.as_rotation_matrix(quat_avg)

def project_points(pts3d, R, t, K, dist):
    rvec, _ = cv2.Rodrigues(R)
    tvec = t.reshape(3,1)
    imgpts, _ = cv2.projectPoints(pts3d, rvec, tvec, K, dist)
    return imgpts.reshape(-1,2)

def estimate_pose(kpsL, kpsR, needle_model, K, T_RL, dist):
    # PnP each
    _, r1, t1 = cv2.solvePnP(needle_model, kpsL, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    _, r2, t2 = cv2.solvePnP(needle_model, kpsR, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    
    # success1, r1, t1, inliers = cv2.solvePnPRansac(needle_model, kpsL, K, None, flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError= 2.0, confidence=0.95)
    # succes2, r2, t2, inliers = cv2.solvePnPRansac(needle_model, kpsL, K, None, flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError= 2.0 , confidence=0.95)
    R1,_ = cv2.Rodrigues(r1); R2,_ = cv2.Rodrigues(r2)
        
    # translate right pose to left camera coordinate system
    T_pnp_2 = np.eye(4); T_pnp_2[:3,:3], T_pnp_2[:3,3] = R2, t2.ravel()
    T_pnp_2 = np.linalg.inv(T_RL).dot(T_pnp_2)
        
    # average rotations using chordal metric from quaternions
    R_avg = mean_rotation_chordal(R1, T_pnp_2[:3, :3])
    t_avg = np.mean(np.concatenate([t1.reshape(3, 1), T_pnp_2[:3, 3].reshape(3, 1)], axis=1), axis=1)

    # on manifold optimization
    T_avg = np.eye(4); T_avg[:3, :3] = R_avg; T_avg[:3, 3] = t_avg

    # translate average pose to right camera
    T_avg = T_RL.dot(T_avg)

    # reprojection error if model_points
    projL = project_points(needle_model, R_avg, t_avg, K, dist)
    projR = project_points(needle_model, T_avg[:3, :3], T_avg[:3, 3], K, dist)
        
    errL = np.linalg.norm(projL - kpsL, axis=1).mean()
    errR = np.linalg.norm(projR - kpsR, axis=1).mean()
    err = (errL + errR) / 2.0

    return (R_avg, t_avg), (r1, t1), (r2, t2), err

def compute_pose_error(pose_est, pose_gt):
    trans_err = np.linalg.norm(pose_est[1] - gt_pose[:3, 3])
    rot_matrix_err, _ = cv2.Rodrigues(pose_gt[:3, :3].dot(pose_est[0].T))
    rot_err = np.linalg.norm(rot_matrix_err)
    return rot_err, trans_err

def compute_reprojection_error(kpsL, kpsR, needle_model, K, T_RL, pose, dist):
    # translate pose to right coordinate system
    T = np.eye(4); T[:3, :3] = pose[0]; T[:3, 3] = pose[1]
    poseR = T_RL.dot(T)

    # reprojection error if model_points
    projL = project_points(needle_model, pose[0], pose[1], K, dist)
    projR = project_points(needle_model, poseR[:3, :3], poseR[:3, 3], K, dist)
        
    errL = np.linalg.norm(projL - kpsL, axis=1).mean()
    errR = np.linalg.norm(projR - kpsR, axis=1).mean()
    err = (errL + errR) / 2.0

    return err

def pc_alignment(source, target, with_scale=False):
    """
    Aligns a source point cloud to a target point cloud using the Umeyama method.
    Returns rotation matrix, translation vector, and (optionally) scale.
    Assumes both arrays are of shape (N, 3).
    """
    assert source.shape == target.shape
    n, m = source.shape
    
    mu_source = source.mean(axis=0)
    mu_target = target.mean(axis=0)
    
    src_demean = source - mu_source
    tgt_demean = target - mu_target
    
    cov = tgt_demean.T.dot(src_demean) / n
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(m)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[-1] = -1
    R = U.dot(np.diag(d)).dot(Vt)
    
    if with_scale:
        var_source = np.var(source, axis=0).sum()
        scale = 1.0 / var_source * np.sum(S * d)
    else:
        scale = 1.0
    
    t = mu_target - scale * R.dot(mu_source)
    return R, t, scale

def fuse_poses(pose_pnp, cov_pnp, pose_pcr, cov_pcr):
    # Convert poses to 6D tangent vectors (using Logmap)
    xp = gtsam.Pose3.Logmap(pose_pnp)  # 6-vector
    xc = gtsam.Pose3.Logmap(pose_pcr)  # 6-vector
    
    # Fuse using covariance intersection (or weighted sum)
    # Here we use inverse-covariance weighting:
    W = np.linalg.inv(cov_pnp) + np.linalg.inv(cov_pcr)
    fused_cov = np.linalg.inv(W)
    fused_x = fused_cov @ (np.linalg.inv(cov_pnp) @ xp + np.linalg.inv(cov_pcr) @ xc)
    fused_pose = gtsam.Pose3.Expmap(fused_x)
    return fused_pose, fused_cov

# -----------------------------------------------------------------------------
# INPUTS / CONSTANTS 
# -----------------------------------------------------------------------------
# 1. Needle Model (always make sure the shape is (N, 3) or (N,4))
N = 10
EPS    = np.deg2rad(-10)
EPS_END = np.deg2rad(-8)
THETA  = np.linspace(np.pi/3, np.pi, num=N).reshape(-1,1)
RADIUS = 0.01018
# local needle keypoints 
kps3d_local = np.hstack([
    RADIUS * np.cos(THETA)  ,
    RADIUS * np.sin(THETA),
    np.zeros_like(THETA)
]).reshape(-1, 3)
# local needle keypoints in homogeneous coordinates
kps3d_local_h = np.hstack((kps3d_local, np.ones((kps3d_local.shape[0], 1)))).reshape(-1, 4)
# precompute pairwise distances between keypoints i and i+1
dists = np.linalg.norm(kps3d_local[1:] - kps3d_local[:-1], axis=1)

# 2. Camera parameters
# - Load stereo calibration
calib = np.load("camera_calibrations/straight_85mm.npz")
T_FL = calib["T_FL"]  # 4×4 Left -> Camera Frame
T_FR = calib["T_FR"]  # 4×4 Right -< Camera Frame
T_WF = calib["T_WF"]  # 4×4 Camera Frame -> World Frame
T_WL = T_WF.dot(T_FL) # 4×4 Left -> World Frame
T_LR = np.linalg.inv(T_FL).dot(T_FR) # 4x4 Right -> Left
T_RL = np.linalg.inv(T_LR) # 4x4 Left -> Right 
F = np.array([[0, 1, 0, 0], [0, 0, -1, 0], [-1, 0, 0, 0], [0, 0, 0, 1]]) # axis swap matrix to convert from AMBF to OpenCV notation
T_RL_CV2 = F.dot(T_RL).dot(np.linalg.inv(F)) # 4x4 Left -> Right in OpenCV notation
T_LR_CV2 = F.dot(T_LR).dot(np.linalg.inv(F))
T_RL_GTSAM = gtsam.Pose3(gtsam.Rot3(T_RL_CV2[:3, :3]),
                         gtsam.Point3(*T_RL_CV2[:3, 3]))
T_LR_GTSAM = gtsam.Pose3(gtsam.Rot3(T_LR_CV2[:3, :3]),
                         gtsam.Point3(*T_LR_CV2[:3, 3]))


# - Compute camera intrinsic parameters
fvg = 1.2 
width = 1920
height = 1080
foc = height / (2 * np.tan(fvg / 2))

K = np.zeros((3, 3))
K[0, 0] = foc
K[1, 1] = foc
K[0, 2] = width / 2
K[1, 2] = height / 2
K[2, 2] = 1.0
dist_C = None
fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
# Convert camera parameters to GTSAM types
K_gtsam = gtsam.Cal3_S2(fx=float(foc), fy=float(foc), s=0.0, u0=float(width), v0=float(height))

# - Build projection matrices
P_left = K.dot(np.hstack((np.eye(3), np.zeros((3, 1)))))  # 3x4 Left camera projection matrix
P_right = K.dot(T_RL_CV2[:3, :])  # 3x4 Right camera projection matrix

# 3. Load dataset and detection model's noise parameters
with open('dataset/dynamic/dist_85mm/dataset_dynamic.json', 'r') as f:
    raw_data = json.load(f)

det_sigmas = np.array([3.0]*7 + [3.0]*3)
dataset = []

for entry in raw_data:
    # Original 2D keypoints
    kps2d_left = np.array(entry['kps2d_left'], dtype=float)
    kps2d_right = np.array(entry['kps2d_right'], dtype=float)
    # Perturb each keypoint
    noise_left = np.random.randn(*kps2d_left.shape) * det_sigmas[:, None]
    noise_right = np.random.randn(*kps2d_right.shape) * det_sigmas[:, None]

    kps2d_left_noisy = kps2d_left + noise_left
    kps2d_right_noisy = kps2d_right + noise_right

    # Build entry with noisy keypoints
    dataset.append({
            'frame': int(entry['frame']),
            'timestamp': float(entry['ts']),
            'kps2d_left': kps2d_left_noisy,
            'kps2d_right': kps2d_right_noisy,
            'gt_pose': np.array(entry['gt_pose'], dtype=float),
            'kps3d': np.array(entry['kps_3d'], dtype=float)
    })

print("Loaded", len(dataset), "shuffles.")

# print("Loaded", len(dataset_shuffles), "shuffles.")

# Noise models
estimation_covariances = np.load("noise_models/estimation_covariances.npy")
velocity_covariances = np.load("noise_models/velocity_covariances.npy")

# -----------------------------------------------------------------------------
# TRACKING SETUP
# -----------------------------------------------------------------------------

# Graph and initial values buffers
params = gtsam.ISAM2Params()
params.relinearizeSkip = 1
lag = 2.0
smoother = gtsam.IncrementalFixedLagSmoother(lag, params)

# Convert noise models to GTSAM types
pnp_cov = gtsam.noiseModel.Gaussian.Covariance(estimation_covariances[0])
pcr_cov = gtsam.noiseModel.Gaussian.Covariance(estimation_covariances[1])

pnp_v_cov = gtsam.noiseModel.Gaussian.Covariance(velocity_covariances[0])
pcr_v_cov = gtsam.noiseModel.Gaussian.Covariance(velocity_covariances[1])


# -----------------------------------------------------------------------------
# MAIN LOOP
# -----------------------------------------------------------------------------
# rot errors lists
rot_errs = []
rot_errs_pnp = []
rot_errs_pcr = []
# trans errors lists
trans_errs = []
trans_errs_pnp = []
trans_errs_pcr = []
# execution times
exec_times = []
# Needle tracking
poses_list = []

new_factors = gtsam.NonlinearFactorGraph()
new_values = gtsam.Values()
new_timestamps = {}

# --- STARTING POSE PRIOR ---
X0 = gtsam.Symbol('X', 0).key()
prior_pose = dataset[0]['gt_pose']

sigmas = [1e-2]*3 + [1e-2]*3
prior_noise = gtsam.noiseModel.Diagonal.Sigmas(sigmas)

prior_pose_gtsam = gtsam.Pose3(gtsam.Rot3(prior_pose[:3, :3]),
                                  gtsam.Point3(prior_pose[0, 3], prior_pose[1, 3], prior_pose[2, 3]))
new_factors.push_back(gtsam.PriorFactorPose3(X0, prior_pose_gtsam, prior_noise))
new_values.insert(X0, prior_pose_gtsam)
new_timestamps[X0] = 0.0

delta_t = 1.0
pnp_count = 0
pcr_count = 0

# Save predictions
opt_predictions = []
pcr_predictions = []
pnp_predictions_left = []
pnp_predictions_right = []


for frame_idx, frame in enumerate(dataset, start=1):
    # print(f"Shuffle {shuffle_idx+1} frame {frame_idx}")
    start = time.perf_counter()
    
    # Read new detections/ground truth
    kps_left = frame['kps2d_left']
    kps_right = frame['kps2d_right']
    gt_pose = frame['gt_pose']
    
    # Generate keys for current frame (reset frame count per shuffle)
    prev_key = gtsam.Symbol('X', frame_idx - 1).key()
    curr_key = gtsam.Symbol('X', frame_idx).key()
    new_timestamps[curr_key] = frame_idx  # delta_t assumed as 1 for simplicity
    
    # Estimate current pose using PnP
    init_pose, pnp_pose_left, pnp_pose_right, repr_err_pnp = estimate_pose(kps_left, kps_right, kps3d_local, K, T_RL_CV2,
                                      np.array([0.0, 0.0, 0.0, 0.0, 0.0]))
    rot_err_pnp, trans_err_pnp = compute_pose_error(init_pose, gt_pose)
    # save for logging
    rot_errs_pnp.append(rot_err_pnp)
    trans_errs_pnp.append(trans_err_pnp)
    
    # Estimate current pose using PCR (point cloud alignment)
    pts3d = cv2.triangulatePoints(P_left, P_right, kps_left.T, kps_right.T)
    pts3d = (pts3d[:3, :] / pts3d[3, :]).T
    R_reg, t_reg, _ = pc_alignment(kps3d_local, pts3d)
    rot_err_pcr, trans_err_pcr = compute_pose_error((R_reg, t_reg), gt_pose)
    # save for logging
    rot_errs_pcr.append(rot_err_pcr)
    trans_errs_pcr.append(trans_err_pcr)
    repr_err_pcr = compute_reprojection_error(kps_left, kps_right, kps3d_local, K, T_RL_CV2,
                                                  (R_reg, t_reg), np.array([0.0, 0.0, 0.0, 0.0, 0.0]))
    
    
    # Log errors before optimization
    # print(f"Frame {frame_idx}: reprojection error pnp = {repr_err_pnp:.4f}px")
    # print(f"Frame {frame_idx}: reprojection error pcr = {repr_err_pcr:.4f}px")

    # print(f"Frame {frame_idx}: PnP error = {trans_err*1000:.4f}mm, {np.rad2deg(rot_err):.4f}deg")
    # print(f"Frame {frame_idx}: PCR manual error = {trans_err_pcr_manual*1000:.4f}mm, {np.rad2deg(rot_err_pcr_manual):.4f}deg")
    
    # Create GTSAM Pose objects
    gtsam_pose_pnp = gtsam.Pose3(gtsam.Rot3(init_pose[0]),
                                     gtsam.Point3(init_pose[1][0], init_pose[1][1], init_pose[1][2]))
    gtsam_pose_pcr = gtsam.Pose3(gtsam.Rot3(R_reg),
                                     gtsam.Point3(*t_reg))
    gtsam_pose_gt = gtsam.Pose3(gtsam.Rot3(gt_pose[:3, :3]), gtsam.Point3(*gt_pose[:3, 3]))
    
    # Cheat Noise
    sigmas = [0.0004]*3+[0.001]*3
    prior_noise = gtsam.noiseModel.Diagonal.Sigmas(sigmas)                                     
    
    # Filter based on reprojection error
    if repr_err_pnp < repr_err_pcr:
        pose = gtsam_pose_pnp
        noise_velocity = pnp_v_cov
        if repr_err_pnp <= 5.0:
            noise_pose = gtsam.noiseModel.Diagonal.Sigmas([1e-3]*6)
        else:
            noise_pose = pnp_cov
        pnp_count += 1
    else:
        pose = gtsam_pose_pcr
        noise_velocity = pcr_v_cov
        if repr_err_pcr <= 5.0:
            noise_pose = gtsam.noiseModel.Diagonal.Sigmas([1e-3]*6)
        else:
            noise_pose = pnp_cov
        pcr_count += 1

    new_values.insert(curr_key, pose)
    poses_list.append(pose)

    # --- VELOCITY FACTOR --- 
    prev_pose = poses_list[frame_idx - 1]
    measurement = prev_pose.between(pose)
    new_factors.push_back(
            gtsam.BetweenFactorPose3(prev_key, curr_key, measurement, noise_velocity)
        )
    # --- CURRENT ESTIMATE FACTOR
    new_factors.push_back(
            gtsam.PriorFactorPose3(curr_key, pose, noise_pose)
        )
    
    # --- CHEAT FACTOR ---
    #new_factors.push_back(gtsam.PriorFactorPose3(curr_key, gtsam_pose_gt, prior_noise))

    # Update the graph
    smoother.update(new_factors, new_values, new_timestamps)

    result = smoother.calculateEstimate()
    optimized_pose = result.atPose3(curr_key)
    optimized_pose = (optimized_pose.rotation().matrix(), optimized_pose.translation())
    # PNP_pose = np.eye(4); PNP_pose[:3, :3] = init_pose[0]; PNP_pose[:3, 3] = init_pose[1]
    PCR_pose = np.eye(4); PCR_pose[:3, :3] = R_reg; PCR_pose[:3, 3] = t_reg
    OPT_pose = np.eye(4); OPT_pose[:3, :3] = optimized_pose[0]; OPT_pose[:3, 3] = optimized_pose[1]
    
    # Save predictions
    opt_predictions.append(OPT_pose)
    pnp_predictions_left.append(pnp_pose_left)
    pnp_predictions_right.append(pnp_pose_right)
    pcr_predictions.append(PCR_pose)

    # Compute errors after optimization for logging
    opt_rot_err, opt_trans_err = compute_pose_error(optimized_pose, gt_pose)

    rot_errs.append(opt_rot_err)
    trans_errs.append(opt_trans_err)

    # print(f"Frame {frame_idx}: Optimized error = {opt_trans_err*1000:.4f}mm, {np.rad2deg(opt_rot_err):.4f}deg")
    # print(f"Frame {frame_idx}: Optimized ceres error = {opt_trans_err_ceres*1000:.4f}mm, {np.rad2deg(opt_rot_err_ceres):.4f}deg")

    # new_factors.saveGraph('single_frame_graph', new_values)
        
    # Clear temporary containers for the next iteration
    new_timestamps.clear()
    new_values.clear()
    new_factors.resize(0)
        
    end = time.perf_counter()

    exec_times.append(end-start)

print(f"Per-frame average time: {np.mean(exec_times)*1000:.2f}ms")
print(f"Used {pnp_count} pnp poses and {pcr_count} pcr poses.")
print(f"Mean errors: {np.mean(trans_errs)*1000:.2f}mm, {np.rad2deg(np.mean(rot_errs)):.5f}deg")
print(f"Std errors: {np.std(trans_errs)*1000:.2f}mm, {np.rad2deg(np.std(rot_errs)):.5f}deg")

print(f"Mean errors pnp: {np.mean(trans_errs_pnp)*1000:.2f}mm, {np.rad2deg(np.mean(rot_errs_pnp)):.5f}deg")
print(f"Std errors pnp: {np.std(trans_errs_pnp)*1000:.2f}mm, {np.rad2deg(np.std(rot_errs_pnp)):.5f}deg")

print(f"Mean errors pcr: {np.mean(trans_errs_pcr)*1000:.2f}mm, {np.rad2deg(np.mean(rot_errs_pcr)):.5f}deg")
print(f"Std errors pcr: {np.std(trans_errs_pcr)*1000:.2f}mm, {np.rad2deg(np.std(rot_errs_pcr)):.5f}deg")


# np.save('results/predictions/dynamic/OPT_poses', opt_predictions)
# np.save('results/predictions/dynamic/PCR_poses', pcr_predictions)
# np.save('results/predictions/dynamic/PNP_poses_left', pnp_predictions_left)
# np.save('results/predictions/dynamic/PNP_poses_right', pnp_predictions_right)


# np.save('results/dynamic_tracking/dist_35mm/dynamic_rot_errs', rot_errs)
# np.save('results/dynamic_tracking/dist_35mm/dynamic_trans_errs', trans_errs)

# np.save('results/dynamic_tracking/dist_35mm/dynamic_rot_errs_pnp', rot_errs_pnp)
# np.save('results/dynamic_tracking/dist_35mm/dynamic_trans_errs_pnp', trans_errs_pnp)

# np.save('results/dynamic_tracking/dist_35mm/dynamic_rot_errs_pcr', rot_errs_pcr)
# np.save('results/dynamic_tracking/dist_35mm/dynamic_trans_errs_pcr', trans_errs_pcr)