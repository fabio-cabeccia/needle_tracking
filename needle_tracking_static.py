import numpy as np
import cv2
import quaternion as qt
import time 
import matplotlib.pyplot as plt
import pickle
from scipy.optimize import least_squares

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

    return (R_avg, t_avg), err

def compute_pose_error(pose_est, pose_gt):
    trans_err = np.linalg.norm(pose_est[1] - pose_gt[:3, 3])
    rot_matrix_err, _ = cv2.Rodrigues(pose_gt[:3, :3].dot(pose_est[0].T))
    rot_err = np.linalg.norm(rot_matrix_err)
    return (rot_err, trans_err)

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
    return (R, t), scale

# -----------------------------------------------------------------------------
# OPT FUNCTIONS
# -----------------------------------------------------------------------------

def pose_from_params(params):
    """
    Given a 6-vector (first 3 are a rotation vector, last 3 are translation),
    compute the rotation matrix and translation vector.
    """
    rvec = params[:3]
    t = params[3:]
    R, _ = cv2.Rodrigues(rvec)
    return R, t

def project_points_pose(pts3d, R, t, K, dist=None):
    """
    Projects 3D points into the image given pose (R, t) and camera intrinsics K.
    pts3d: (N,3)
    returns projected points as (N,2)
    """
    rvec, _ = cv2.Rodrigues(R)
    tvec = t.reshape(3, 1)
    imgpts, _ = cv2.projectPoints(pts3d, rvec, tvec, K, dist)
    return imgpts.reshape(-1, 2)

def residuals(params, pts3d_local, kps_left_meas, kps_right_meas, K, T_RL):
    """
    Computes reprojection error residuals.
      - Uses the current pose given by 'params' (left camera pose)
      - Projects pts3d_local to left view and to right view
      - For the right view, the left pose is transformed by T_RL.
      - Returns the concatenated residual vector.
    """
    # Left pose from current parameters
    R_left, t_left = pose_from_params(params)
    proj_left = project_points_pose(pts3d_local, R_left, t_left, K)
    
    # Convert left pose to homogeneous 4x4:
    pose_left = np.eye(4)
    pose_left[:3, :3] = R_left
    pose_left[:3, 3] = t_left
    
    # Compute right camera pose: pose_right = T_RL * pose_left
    pose_right = T_RL.dot(pose_left)
    R_right = pose_right[:3, :3]
    t_right = pose_right[:3, 3]
    proj_right = project_points_pose(pts3d_local, R_right, t_right, K)
    
    res_left = (proj_left - kps_left_meas).ravel()
    res_right = (proj_right - kps_right_meas).ravel()
    return np.concatenate([res_left, res_right])

def complete_residuals(params, pts3d_local, kps_left_meas, kps_right_meas, K, T_RL, chord_gt, chord_weight=1.0):
    """
    Computes reprojection residuals plus chord residuals.
      - Uses the current pose given by 'params' (left camera pose)
      - Projects pts3d_local into left view and into right view (via T_RL)
      - Also computes distances (chords) between consecutive transformed 3D points, 
        and penalizes deviations from the precomputed ground-truth chord lengths.
      - Returns the concatenated residual vector.
    """
    # --- Reprojection residuals ---
    # Left pose from current parameters
    R_left, t_left = pose_from_params(params)
    proj_left = project_points_pose(pts3d_local, R_left, t_left, K)
    
    # Convert left pose to homogeneous 4x4
    pose_left = np.eye(4)
    pose_left[:3, :3] = R_left
    pose_left[:3, 3] = t_left
    
    # Compute right camera pose (left pose transformed by T_RL)
    pose_right = T_RL.dot(pose_left)
    R_right = pose_right[:3, :3]
    t_right = pose_right[:3, 3]
    proj_right = project_points_pose(pts3d_local, R_right, t_right, K)
    
    res_left = (proj_left - kps_left_meas).ravel()
    res_right = (proj_right - kps_right_meas).ravel()
    
    # --- Chord residuals ---
    # Transform the needle model points into the left camera frame.
    # pts3d_local has shape (N,3)
    pts_transformed = (R_left @ pts3d_local.T).T + t_left.reshape(1,3)
    # Compute distances between consecutive points.
    chords = np.linalg.norm(pts_transformed[1:] - pts_transformed[:-1], axis=1)
    # Compute residuals: difference between current chords and ground-truth chords.
    residual_chords = chord_weight * (chords - chord_gt)
    
    # Concatenate all residuals
    return np.concatenate([res_left, res_right, residual_chords])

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
chord_gt = np.linalg.norm(kps3d_local[1:] - kps3d_local[:-1], axis=1)
# 2. Camera parameters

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

# 3. Load dataset and detection model's noise parameters
with open('dataset/static/dist_85mm/dataset_static_85mm.pkl', "rb") as f:
    raw_data = pickle.load(f)

det_sigmas = np.array([3.0]*10)

dataset = []
opt_poses = []
# for entry in raw_data:
#     # Original 2D keypoints
#     kps2d_left = np.array(entry['keypoints_left'], dtype=float).reshape(-1, 2)
#     kps2d_right = np.array(entry['keypoints_right'], dtype=float).reshape(-1, 2)
#     # Perturb each keypoint
#     noise_left = np.random.randn(*kps2d_left.shape) * det_sigmas[:, None]
#     noise_right = np.random.randn(*kps2d_right.shape) * det_sigmas[:, None]

#     kps2d_left_noisy = kps2d_left + noise_left
#     kps2d_right_noisy = kps2d_right + noise_right

#     # Display the image
#     img = entry['left_img']
#     cv2.imshow("Image", img)
#     print("Press 'y' to accept this image, or any other key to skip.")
#     key = cv2.waitKey(0)
#     cv2.destroyAllWindows()

#     # If the user presses the 'y' key (ASCII 121), append the entry.
#     if key == ord('y'):
#         dataset.append({
#             'img': img,
#             'kps2d_left': kps2d_left_noisy,
#             'kps2d_right': kps2d_right_noisy,
#             'gt_pose': np.array(entry['T_LN_CV2'], dtype=float),
#             'kps3d': np.array(entry['keypoints_3d'], dtype=float)
#         })
for entry in raw_data:
    # Original 2D keypoints
    kps2d_left = np.array(entry['keypoints_left'], dtype=float).reshape(-1, 2)
    kps2d_right = np.array(entry['keypoints_right'], dtype=float).reshape(-1, 2)
    # Perturb each keypoint
    noise_left = np.random.randn(*kps2d_left.shape) * det_sigmas[:, None]
    noise_right = np.random.randn(*kps2d_right.shape) * det_sigmas[:, None]
    kps2d_left_noisy = kps2d_left + noise_left
    kps2d_right_noisy = kps2d_right + noise_right

    # Build entry with noisy keypoints
    dataset.append({
        'img': entry['left_img'],
        'kps2d_left': kps2d_left_noisy,
        'kps2d_right': kps2d_right_noisy,
        'gt_pose': np.array(entry['T_LN_CV2'], dtype=float),
        'kps3d': np.array(entry['keypoints_3d'], dtype=float)
    })

print("Loaded", len(dataset), "shuffles.")

# with open("dataset/dataset_static_filtered.pkl", "wb") as f:
#     pickle.dump(dataset, f)

# - Build projection matrices
P_left = K.dot(np.hstack((np.eye(3), np.zeros((3, 1)))))  # 3x4 Left camera projection matrix
P_right = K.dot(raw_data[0]['P_right'])  # 3x4 Right camera projection matrix
T_RL = np.eye(4); T_RL[:3, :3] = raw_data[0]['P_right'][:3, :3]; T_RL[:3, 3] = raw_data[0]['P_right'][:3, 3]
T_LR = np.linalg.inv(T_RL)
# -----------------------------------------------------------------------------
# STATIC POSE ESTIMATION
# -----------------------------------------------------------------------------
rot_errs = []
trans_errs = []

rot_errs_pcr = []
trans_errs_pcr  = []

rot_errs_pnp = []
trans_errs_pnp = []

PTP_predictions = []

for i, frame in enumerate(dataset):
    # Read new detections/ground truth
    kps_left = frame['kps2d_left']
    kps_right = frame['kps2d_right']
    gt_pose = frame['gt_pose']
    img = frame['img']

    # Pose guesses
    # PNP
    pose_pnp, repr_err_pnp = estimate_pose(kps_left, kps_right, kps3d_local, K, T_RL,
                                      np.array([0.0, 0.0, 0.0, 0.0, 0.0]))
    # PCR
    pts3d = cv2.triangulatePoints(P_left, P_right, kps_left.T, kps_right.T)
    pts3d = (pts3d[:3, :] / pts3d[3, :]).T
    pose_pcr, _ = pc_alignment(kps3d_local, pts3d)
    repr_err_pcr = compute_reprojection_error(kps_left, kps_right, kps3d_local, K, T_RL,
                                                  pose_pcr, np.array([0.0, 0.0, 0.0, 0.0, 0.0]))

    # Ground truth pose errors for logging
    pnp_err = compute_pose_error(pose_pnp, gt_pose)
    pcr_err = compute_pose_error(pose_pcr, gt_pose)
    rot_errs_pnp.append(pnp_err[0]); trans_errs_pnp.append(pnp_err[1])
    rot_errs_pcr.append(pcr_err[0]); trans_errs_pcr.append(pcr_err[1]) 

    if repr_err_pnp < repr_err_pcr:
        pose = pose_pnp
        pose_repr_err = repr_err_pnp
    else:
        pose = pose_pcr
        pose_repr_err = repr_err_pcr

    PTP_pose = np.eye(4); PTP_pose[:3, :3] = pose[0]; PTP_pose[:3, 3] = pose[1]
    PTP_predictions.append(PTP_pose)
    
    init_rvec = cv2.Rodrigues(pose[0])[0].flatten()
    init_tvec = pose[1].flatten()
    init_params = np.hstack([init_rvec, init_tvec])
    start = time.perf_counter()
    result = least_squares(
        residuals, #complete_residuals,
        init_params,
        args=(kps3d_local, kps_left, kps_right, K, T_RL),#, chord_gt, 1e2),
        jac = '2-point',
        method='trf',           # 'trf' supports robust loss
        loss='linear',           # robust loss to mitigate outliers
        f_scale=0.95,            # scale factor for the loss; adjust if needed
        xtol=1e-12,             # tolerance on the solution
        ftol=1e-12,             # tolerance on the cost function value
        gtol=1e-12,             # tolerance on the gradient
        max_nfev=20,           # maximum function evaluations; adjust if needed
        verbose=2,               # print iteration stats
        tr_solver='exact'
    )
    end = time.perf_counter()
    print(f"opt time: {(end-start)*1000}s")
    opt_params = result.x
    R_opt, t_opt = pose_from_params(opt_params)
    OPT_pose = np.eye(4); OPT_pose[:3, :3] = R_opt; OPT_pose[:3, 3] = t_opt
    opt_poses.append(OPT_pose)
    opt_err = compute_pose_error((R_opt, t_opt), gt_pose)
    rot_errs.append(opt_err[0]); trans_errs.append(opt_err[1])

    print(f"Frame {i}: Optimized error = {opt_err[1]*1000:.4f}mm, {np.rad2deg(opt_err[0]):.4f}deg")
    print(f"Frame {i}: PnP error = {pnp_err[1]*1000:.4f}mm, {np.rad2deg(pnp_err[0]):.4f}deg")
    print(f"Frame {i}: PCR error = {pcr_err[1]*1000:.4f}mm, {np.rad2deg(pcr_err[0]):.4f}deg")

print(f"Optimized errors.\nMean: trans = {np.mean(trans_errs)*1000:.4f}mm, rot = {np.deg2rad(np.mean(rot_errs)):.4f}deg")
print(f"Std: trans = {np.std(trans_errs)*1000:.4f}mm, rot = {np.deg2rad(np.std(rot_errs)):.4f}deg")

print(f"PnP errors.\nMean: trans = {np.mean(trans_errs_pnp)*1000:.4f}mm, rot = {np.deg2rad(np.mean(rot_errs_pnp)):.4f}deg")
print(f"Std: trans = {np.std(trans_errs_pnp)*1000:.4f}mm, rot = {np.deg2rad(np.std(rot_errs_pnp)):.4f}deg")

print(f"PcR errors.\nMean: trans = {np.mean(trans_errs_pcr)*1000:.4f}mm, rot = {np.deg2rad(np.mean(rot_errs_pcr)):.4f}deg")
print(f"Std: trans = {np.std(trans_errs_pcr)*1000:.4f}mm, rot = {np.deg2rad(np.mean(rot_errs_pcr)):.4f}deg")

np.save('results/predictions/static/PTP_poses.npy', np.array(PTP_predictions))
# np.save('results/predictions/static/OPT_poses.npy', np.array(opt_poses))

# np.save('results/static_tracking/dist_85mm/with_chord/rot_errs', rot_errs)
# np.save('results/static_tracking/dist_85mm/with_chord/trans_errs', trans_errs)   

# np.save('results/static_tracking/dist_85mm/with_chord/rot_errs_pnp', rot_errs_pnp)   
# np.save('results/static_tracking/dist_85mm/with_chord/trans_errs_pnp', trans_errs_pnp)   

# np.save('results/static_tracking/dist_85mm/with_chord/rot_errs_pcr', rot_errs_pcr)   
# np.save('results/static_tracking/dist_85mm/with_chord/trans_errs_pcr', trans_errs_pcr)   






