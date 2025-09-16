import gtsam
import numpy as np
import cv2
import quaternion as qt
import json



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
    R1,_ = cv2.Rodrigues(r1); R2,_ = cv2.Rodrigues(r2)
        
    # translate right pose to left camera coordinate system
    T_pnp_2 = np.eye(4); T_pnp_2[:3,:3], T_pnp_2[:3,3] = R2, t2.ravel()
    T_pnp_2 = np.linalg.inv(T_RL).dot(T_pnp_2)
        
    # average rotations using chordal metric from quaternions
    R_avg = mean_rotation_chordal(R1, T_pnp_2[:3, :3])
    t_avg = np.mean(np.concatenate([t1.reshape(3, 1), T_pnp_2[:3, 3].reshape(3, 1)], axis=1), axis=1)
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
    return rot_err, trans_err

def compute_pairwise_error(pose_a, pose_b):
    R_a, t_a = pose_a
    R_b, t_b = pose_b

    # translation error
    trans_err_vec = t_b - t_a

    # rotation error via axis-angle
    R_err = R_a.T.dot(R_b)
    rvec, _ = cv2.Rodrigues(R_err)
    rot_err_vec = rvec.flatten()

    return trans_err_vec, rot_err_vec

def compute_relative_error(est_pose_prev, est_pose_curr, gt_pose_prev, gt_pose_curr):
    """
    Given two successive estimated poses and ground truth poses,
    compute the 6D error vector between the relative motions.
    
    Each pose is assumed to be:
       - estimated: a tuple of (R, t) where R is 3x3 and t is a (3,) vector.
       - ground truth: a 4x4 numpy array, where the rotation is in [:3, :3]
         and translation in [:3, 3].
    The relative motion error is computed as:
       error = Log( (T_gt_rel)⁻¹ ∘ T_est_rel )
    """
    # Estimated relative motion:
    R_est_prev, t_est_prev = est_pose_prev
    R_est_curr, t_est_curr = est_pose_curr
    R_est_rel = R_est_prev.T.dot(R_est_curr)       # relative rotation in estimated frame
    t_est_rel = R_est_prev.T.dot(t_est_curr - t_est_prev)
    
    # Ground-truth relative motion:
    R_gt_prev = gt_pose_prev[:3, :3]
    t_gt_prev = gt_pose_prev[:3, 3]
    R_gt_curr = gt_pose_curr[:3, :3]
    t_gt_curr = gt_pose_curr[:3, 3]
    R_gt_rel = R_gt_prev.T.dot(R_gt_curr)
    t_gt_rel = R_gt_prev.T.dot(t_gt_curr - t_gt_prev)
    
    # Compute error between relative motions:
    # Using GTSAM’s Logmap for Pose3 differences.
    # First, build Pose3 objects
    T_est_rel = gtsam.Pose3(gtsam.Rot3(R_est_rel), gtsam.Point3(t_est_rel))
    T_gt_rel = gtsam.Pose3(gtsam.Rot3(R_gt_rel), gtsam.Point3(t_gt_rel))
    # The residual is: Log( (T_gt_rel)⁻¹ ∘ T_est_rel )
    T_error = T_gt_rel.inverse().compose(T_est_rel)
    error_6d = np.array(gtsam.Pose3.Logmap(T_error))  # shape (6,)
    
    return error_6d

def compute_velocity_covariances_for_shuffle(shuffle):
    """
    Given a shuffle (a list of frames) where each frame is a dictionary
    that contains:
        'gt_pose'   : the ground truth 4x4 pose,
        'pnp_pose'  : the PnP estimated pose as a gtsam.Pose3,
        'pcr_pose'  : the PCR estimated pose as a gtsam.Pose3,
    compute the robust 6×6 velocity (relative motion) covariances separately
    for the PnP and the PCR pose estimates.
    
    Returns:
      robust_mean_pnp, robust_cov_pnp, robust_mean_pcr, robust_cov_pcr
    """
    from sklearn.covariance import MinCovDet
    
    errors_pnp = []
    errors_pcr = []
    
    # Ensure at least two frames exist
    if len(shuffle) < 2:
        return None, None, None, None
    
    for i in range(1, len(shuffle)):
        gt_prev = shuffle[i-1]['gt_pose']
        gt_curr = shuffle[i]['gt_pose']
        
        # PnP relative error
        pnp_pose_prev = shuffle[i-1]['pnp_pose']
        pnp_pose_curr = shuffle[i]['pnp_pose']
        R_prev = pnp_pose_prev.rotation().matrix()
        t_prev = np.array(pnp_pose_prev.translation())
        R_curr = pnp_pose_curr.rotation().matrix()
        t_curr = np.array(pnp_pose_curr.translation())
        err_pnp = compute_relative_error((R_prev, t_prev), (R_curr, t_curr),
                                         gt_prev, gt_curr)
        errors_pnp.append(err_pnp)
        
        # PCR relative error
        pcr_pose_prev = shuffle[i-1]['pcr_pose']
        pcr_pose_curr = shuffle[i]['pcr_pose']
        R_prev = pcr_pose_prev.rotation().matrix()
        t_prev = np.array(pcr_pose_prev.translation())
        R_curr = pcr_pose_curr.rotation().matrix()
        t_curr = np.array(pcr_pose_curr.translation())
        err_pcr = compute_relative_error((R_prev, t_prev), (R_curr, t_curr),
                                         gt_prev, gt_curr)
        errors_pcr.append(err_pcr)
    
    errors_pnp = np.array(errors_pnp)  # shape (N-1, 6)
    errors_pcr = np.array(errors_pcr)  # shape (N-1, 6)
    
    mcd_pnp = MinCovDet().fit(errors_pnp)
    robust_cov_pnp = mcd_pnp.covariance_
    robust_mean_pnp = mcd_pnp.location_
    
    mcd_pcr = MinCovDet().fit(errors_pcr)
    robust_cov_pcr = mcd_pcr.covariance_
    robust_mean_pcr = mcd_pcr.location_
    
    return robust_mean_pnp, robust_cov_pnp, robust_mean_pcr, robust_cov_pcr

def compute_absolute_error(est_pose, gt_pose):
    """
    Compute the absolute 6D error between an estimated pose and a ground truth pose.
    est_pose should be a gtsam.Pose3 object.
    gt_pose is a 4x4 numpy array.
    
    The error is computed as:
      error = Log( (T_gt)^(-1) ∘ T_est )
    which gives a 6D vector [dx, dy, dz, droll, dpitch, dyaw].
    """
    # Build a Pose3 for the ground truth.
    gt_T = gtsam.Pose3(gt_pose)
    T_error = gt_T.inverse().compose(est_pose)
    error_6d = np.array(gtsam.Pose3.Logmap(T_error))
    return error_6d

def compute_absolute_covariances_for_shuffle(shuffle):
    """
    Given a shuffle (a list of frames) where each frame is a dictionary
    that contains:
        'gt_pose'   : ground truth 4x4 pose (numpy array),
        'pnp_pose'  : the PnP estimated pose as a gtsam.Pose3,
        'pcr_pose'  : the PCR estimated pose as a gtsam.Pose3,
    compute the robust absolute 6×6 covariance for both PnP and PCR estimates.
    
    Returns:
      mean_abs_pnp, cov_abs_pnp, mean_abs_pcr, cov_abs_pcr
    """
    from sklearn.covariance import MinCovDet

    errors_pnp = []
    errors_pcr = []
    
    # Loop over all frames in the shuffle
    for frame in shuffle:
        gt_pose = frame['gt_pose']
        pnp_pose = frame['pnp_pose']
        pcr_pose = frame['pcr_pose']
        
        err_pnp = compute_absolute_error(pnp_pose, gt_pose)
        errors_pnp.append(err_pnp)
        
        err_pcr = compute_absolute_error(pcr_pose, gt_pose)
        errors_pcr.append(err_pcr)
    
    errors_pnp = np.array(errors_pnp)  # shape (N, 6)
    errors_pcr = np.array(errors_pcr)  # shape (N, 6)
    
    # Compute robust statistics
    mcd_pnp = MinCovDet().fit(errors_pnp)
    cov_abs_pnp = mcd_pnp.covariance_
    mean_abs_pnp = mcd_pnp.location_
    
    mcd_pcr = MinCovDet().fit(errors_pcr)
    cov_abs_pcr = mcd_pcr.covariance_
    mean_abs_pcr = mcd_pcr.location_
    
    return mean_abs_pnp, cov_abs_pnp, mean_abs_pcr, cov_abs_pcr

def compute_6d_error(R_a, t_a, R_b, t_b):
    # 1) relative rotation
    R_err = R_a.T @ R_b
    rvec, _ = cv2.Rodrigues(R_err)     # shape (3,1)
    rot_err = rvec.flatten()           # [ωx, ωy, ωz]

    # 2) relative translation (in frame A)
    #    if you want it in A’s frame: t_err = R_a.T @ (t_b - t_a)
    t_err = t_b - t_a                  # [dx, dy, dz]

    # 3) concatenate into one 6-vector
    return np.hstack([t_err, rot_err])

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
calib = np.load("camera_calibrations/straight.npz")
T_FL = calib["T_FL"]  # 4×4 Left -> Camera Frame
T_FR = calib["T_FR"]  # 4×4 Right -< Camera Frame
T_WF = calib["T_WF"]  # 4×4 Camera Frame -> World Frame
T_WL = T_WF.dot(T_FL) # 4×4 Left -> World Frame
T_LR = np.linalg.inv(T_FL).dot(T_FR) # 4x4 Right -> Left
T_RL = np.linalg.inv(T_LR) # 4x4 Left -> Right 
F = np.array([[0, 1, 0, 0], 
              [0, 0, -1, 0], 
              [-1, 0, 0, 0], 
              [0, 0, 0, 1]]) # axis swap matrix to convert from AMBF to OpenCV notation
T_RL_CV2 = F.dot(T_RL).dot(np.linalg.inv(F)) # 4x4 Left -> Right in OpenCV notation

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

# - Build projection matrices
P_left = K.dot(np.hstack((np.eye(3), np.zeros((3, 1)))))  # 3x4 Left camera projection matrix
P_right = K.dot(T_RL_CV2[:3, :])  # 3x4 Right camera projection matrix

# 3. Load dataset and detection model's noise parameters
dataset = []
det_sigmas = np.array([3.0]*7 + [4.0]*3)
covs2d = [np.diag([s**2, s**2]) for s in det_sigmas]
np.random.seed(42)  # for reproducibility


with open('dataset/dynamic/dataset_dynamic.json', 'r') as f:
    raw_data = json.load(f)

det_sigmas = np.array([3.0]*7 + [4.0]*3)

# LOAD SHUFFLES

# shuffles = [(0, 450), (555, 670), (720, 865), (1575, 1650),
#             (1710, 1810), (2920, 4215), (5071, 5354), (5430, 6800)]
# dataset_shuffles = []
# for start, stop in shuffles:
#     shuffle_data = []
#     for entry in raw_data[start:stop]:
#         # Original 2D keypoints
#         kps2d_left = np.array(entry['kps2d_left'], dtype=float)
#         kps2d_right = np.array(entry['kps2d_right'], dtype=float)
#         # Perturb each keypoint
#         noise_left = np.random.randn(*kps2d_left.shape) * det_sigmas[:, None]
#         noise_right = np.random.randn(*kps2d_right.shape) * det_sigmas[:, None]

#         kps2d_left_noisy = kps2d_left + noise_left
#         kps2d_right_noisy = kps2d_right + noise_right

#         # pnp
#         pnp_pose, _ = estimate_pose(kps2d_left_noisy, kps2d_right_noisy, kps3d_local,
#                                     K, T_RL_CV2, np.array([0.0, 0.0, 0.0, 0.0, 0.0]))
        
#         # pcr
#         pts4d = cv2.triangulatePoints(P_left, P_right, kps2d_left_noisy.reshape(-1,1,2), 
#                                       kps2d_right_noisy.reshape(-1,1,2))
#         pts3d_tri = (pts4d[:3]/pts4d[3]).T # (N,3)

#         R_reg, t_reg, _ = pc_alignment(kps3d_local, pts3d_tri)

        
#         # Build entry with noisy keypoints
#         shuffle_data.append({
#             'frame': int(entry['frame']),
#             'timestamp': float(entry['ts']),
#             'kps2d_left': kps2d_left_noisy,
#             'kps2d_right': kps2d_right_noisy,
#             'gt_pose': np.array(entry['gt_pose'], dtype=float),
#             'kps3d': np.array(entry['kps_3d'], dtype=float),
#             'pnp_pose': gtsam.Pose3(gtsam.Rot3(pnp_pose[0]), gtsam.Point3(pnp_pose[1])),
#             'pcr_pose': gtsam.Pose3(gtsam.Rot3(R_reg), gtsam.Point3(*t_reg))
#         })

#     dataset_shuffles.append(shuffle_data)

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

    # pnp
    pnp_pose, _ = estimate_pose(kps2d_left_noisy, kps2d_right_noisy, kps3d_local,
                                    K, T_RL_CV2, np.array([0.0, 0.0, 0.0, 0.0, 0.0]))
        
    # pcr
    pts4d = cv2.triangulatePoints(P_left, P_right, kps2d_left_noisy.reshape(-1,1,2), 
                                      kps2d_right_noisy.reshape(-1,1,2))
    pts3d_tri = (pts4d[:3]/pts4d[3]).T # (N,3)

    R_reg, t_reg, _ = pc_alignment(kps3d_local, pts3d_tri)

        
    # Build entry with noisy keypoints
    dataset.append({
            'frame': int(entry['frame']),
            'timestamp': float(entry['ts']),
            'kps2d_left': kps2d_left_noisy,
            'kps2d_right': kps2d_right_noisy,
            'gt_pose': np.array(entry['gt_pose'], dtype=float),
            'kps3d': np.array(entry['kps_3d'], dtype=float),
            'pnp_pose': gtsam.Pose3(gtsam.Rot3(pnp_pose[0]), gtsam.Point3(pnp_pose[1])),
            'pcr_pose': gtsam.Pose3(gtsam.Rot3(R_reg), gtsam.Point3(*t_reg))
        })


print("Loaded", len(dataset), "shuffles.")

# Assume 'shuffle' is a single shuffle (a list of frame dictionaries)
shuffle = dataset  # or choose one, e.g.: shuffle = dataset[0]

mean_pnp, cov_pnp, mean_pcr, cov_pcr = compute_velocity_covariances_for_shuffle(shuffle)
if cov_pnp is not None and cov_pcr is not None:
    print("PnP velocity covariance:\n", cov_pnp)
    print("PCR velocity covariance:\n", cov_pcr)
else:
    print("Not enough data for velocity covariance.")

np.save('noise_models/velocity_covariances', (cov_pnp, cov_pcr))

# For absolute covariances, assume 'shuffle_abs' is a single shuffle (a list of frame dictionaries)
shuffle_abs = dataset  # or choose one shuffle if dataset_shuffles is a list of shuffles

mean_abs_pnp, cov_abs_pnp, mean_abs_pcr, cov_abs_pcr = compute_absolute_covariances_for_shuffle(shuffle_abs)
if cov_abs_pnp is not None and cov_abs_pcr is not None:
    print("Absolute PnP covariance:\n", cov_abs_pnp)
    print("Absolute PCR covariance:\n", cov_abs_pcr)
else:
    print("Not enough data to compute absolute covariances.")

np.save('noise_models/estimation_covariances', (cov_abs_pnp, cov_abs_pcr))

# velocity_covariances = []
# for shuffle_idx, shuffle in enumerate(dataset):
#     mean_pnp, cov_pnp, mean_pcr, cov_pcr = compute_velocity_covariances_for_shuffle(shuffle)
#     if cov_pnp is not None and cov_pcr is not None:
#         velocity_covariances.append((cov_pnp, cov_pcr))
#         print(f"Shuffle {shuffle_idx+1} PnP velocity covariance:\n", cov_pnp)
#         print(f"Shuffle {shuffle_idx+1} PCR velocity covariance:\n", cov_pcr)
#     else:
#         print(f"Shuffle {shuffle_idx+1}: Not enough data for velocity covariance.")

# np.save('shuffles_covariances', velocity_covariances)

# abs_velocity_covariances = []
# for shuffle_idx, shuffle in enumerate(dataset_shuffles):
#     mean_abs_pnp, cov_abs_pnp, mean_abs_pcr, cov_abs_pcr = compute_absolute_covariances_for_shuffle(shuffle)
#     if cov_abs_pnp is not None and cov_abs_pcr is not None:
#         abs_velocity_covariances.append((cov_abs_pnp, cov_abs_pcr))
#         print(f"Shuffle {shuffle_idx+1} absolute PnP covariance:\n", cov_abs_pnp)
#         print(f"Shuffle {shuffle_idx+1} absolute PCR covariance:\n", cov_abs_pcr)
#     else:
#         print(f"Shuffle {shuffle_idx+1}: Not enough data to compute absolute covariances.")

# np.save('methods_covariances_per_shuffle', abs_velocity_covariances)

# estimated_poses = []
# pcr_6d_errors = []
# pnp_6d_errors = []
# for entry in dataset:
#     # --- 1. Solve PnP in each view ---
#     obj_pts = kps3d_local.reshape(-1,1,3).astype(np.float32)
#     img_pts_l = entry['kps2d_left'].reshape(-1,2).astype(np.float32)
#     img_pts_r = entry['kps2d_right'].reshape(-1,2).astype(np.float32)
#     pts3d_gt    = entry['kps3d'] 
#     gt_pose = entry['gt_pose']  # ground truth pose in world frame
    
#     _, r1, t1 = cv2.solvePnP(obj_pts, img_pts_l, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
#     _, r2, t2 = cv2.solvePnP(obj_pts, img_pts_r, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
#     R1,_ = cv2.Rodrigues(r1); R2,_ = cv2.Rodrigues(r2)
        
#     # translate right pose to left camera coordinate system
#     T_pnp_2 = np.eye(4); T_pnp_2[:3,:3], T_pnp_2[:3,3] = R2, t2.ravel()
#     T_pnp_2 = np.linalg.inv(T_RL_CV2).dot(T_pnp_2)
        
#     # average rotations using chordal metric from quaternions
#     R_avg = mean_rotation_chordal(R1, T_pnp_2[:3, :3])
#     t_avg = np.mean(np.concatenate([t1.reshape(3, 1), T_pnp_2[:3, 3].reshape(3, 1)], axis=1), axis=1)
#     T_avg = np.eye(4); T_avg[:3, :3] = R_avg; T_avg[:3, 3] = t_avg

#     estimated_poses.append((R_avg, t_avg))
#     pnp_6d_errors.append(compute_6d_error(R_avg, t_avg, gt_pose[:3,:3], gt_pose[:3, 3]))

#     # --- 2. Reproject canonical points into left camera frame ---
#     # (since t_avg is needle→left_cam, transform points)
#     pts_cam = (T_avg[:3,:3] @ kps3d_local.T).T + T_avg[:3,3]
#     pts_cam_gt = (gt_pose[:3,:3] @ kps3d_local.T).T + gt_pose[:3,3]
#     # print(f"Pts_cam err: {(pts_cam-pts3d_gt)*1000}mm")
#     # print(f"Pts_cam_gt: {(pts_cam_gt-pts3d_gt)*1000}")

    
#     # --- 3. Compute observed chord lengths and errors ---
#     for i in range(num_chords):
#         chord_obs = np.linalg.norm(pts_cam[i+1] - pts_cam[i])
#         chord_errors[i].append(chord_obs - true_chords[i])

#     # --- 4. Compute observed errors between reprojected points and original keypoints in 3D (both triangulated points and from the needle's pose) ---

#     pts4d = cv2.triangulatePoints(P_left, P_right, img_pts_l.reshape(-1,1,2), img_pts_r.reshape(-1,1,2))
#     pts3d_tri = (pts4d[:3]/pts4d[3]).T # (N,3)

#     err_tri = pts3d_tri - pts3d_gt    # (N,3)
#     err_cam = pts_cam   - pts3d_gt    # (N,3)

#     # --- Compute pcr pose --- 
#     R_reg, t_reg, _ = pc_alignment(kps3d_local, pts3d_tri)
#     # --- Compute 6d error ---
#     pcr_6d_errors.append(compute_6d_error(R_reg, t_reg, gt_pose[:3,:3], gt_pose[:3, 3]))


#     for i in range(N):
#         tri_errors[i].append(err_tri[i])
#         cam_errors[i].append(err_cam[i])

# # PCR COVARIANCE
# cov_pcr = MinCovDet().fit(np.array(pcr_6d_errors)).covariance_
# # print("PCR 6x6 noise covariance:\n", cov_pcr)
# # PnP COVARIANCE
# cov_pnp = MinCovDet().fit(np.array(pnp_6d_errors)).covariance_
# print("Pnp 6x6 noise covariance:\n", cov_pnp)
# # VELOCITY COVARIANCE
# tvec_err = []
# rvec_err = []
# for i in range(1, len(estimated_poses)):
#     # --- build est. relative motion ---
#     R_prev_est, t_prev_est = estimated_poses[i-1]
#     R_curr_est, t_curr_est = estimated_poses[i]
#     # Δ_est = (R_prev_est, t_prev_est)^(-1) * (R_curr_est, t_curr_est)
#     R_est_rel = R_prev_est.T.dot(R_curr_est)
#     t_est_rel = R_prev_est.T.dot(t_curr_est - t_prev_est)

#     # --- build gt relative motion ---
#     gt_prev = dataset[i-1]['gt_pose']
#     gt_curr = dataset[i  ]['gt_pose']
#     R_prev_gt = gt_prev[:3, :3]
#     t_prev_gt = gt_prev[:3,  3]
#     R_curr_gt = gt_curr[:3, :3]
#     t_curr_gt = gt_curr[:3,  3]
#     R_gt_rel = R_prev_gt.T.dot(R_curr_gt)
#     t_gt_rel = R_prev_gt.T.dot(t_curr_gt - t_prev_gt)

#     # --- compute the 6-vector error between the two rel. transforms ---
#     t_err, r_err = compute_pairwise_error(
#         (R_est_rel, t_est_rel),
#         (R_gt_rel,  t_gt_rel)
#     )

#     r_err = np.array(r_err).reshape(-1)[:3]

#     tvec_err.append(np.array(t_err).reshape(-1)[:3])
#     rvec_err.append(r_err)

# X_t = np.stack(tvec_err, axis=0)       # shape (N,3)
# X_r = np.stack(rvec_err, axis=0)       # shape (N,3)
# X   = np.hstack([X_t, X_r])            # shape (N,6)

# mcd = MinCovDet().fit(X)

# # Step 3: get your robust covariance and mean
# robust_mean       = mcd.location_      # shape (6,)
# robust_covariance = mcd.covariance_    # shape (6,6)

# # print("Robust mean [dx,dy,dz,droll,dpitch,dyaw]:\n", robust_mean)
# # print("\nRobust 6x6 covariance:\n", robust_covariance)

# # Assuming delta_t between frames is 1.0 (adjust if your frame rate is different)
# delta_t = 1.0

# # 1. Build the acceleration‐error list by differencing consecutive rows of X
# acc_errors = []
# for i in range(1, X.shape[0]):
#     # acceleration = (v_err[i] - v_err[i-1]) / dt
#     acc = (X[i] - X[i-1]) / delta_t
#     acc_errors.append(acc)

# # 2. Stack into an array of shape (N-1, 6)
# X_acc = np.stack(acc_errors, axis=0)

# # 3. Fit the robust estimator on these acceleration errors
# mcd_acc = MinCovDet().fit(X_acc)

# # 4. Extract mean and covariance
# robust_mean_acc       = mcd_acc.location_      # shape (6,)
# robust_covariance_acc = mcd_acc.covariance_    # shape (6,6)

# # print("Robust acceleration mean [ax, ay, az, aroll, apitch, ayaw]:\n", robust_mean_acc)
# # print("\nRobust 6x6 acceleration covariance:\n", robust_covariance_acc)

# # --- 5. Compute standard deviation per chord ---
# sigmas_chords = [np.std(errors, ddof=1) for errors in chord_errors]
# cov_tri = []  
# cov_cam = [] 
# for i in range(N):
#     # stack to shape (n_frames,3)
#     arr_tri = np.vstack(tri_errors[i])
#     arr_cam = np.vstack(cam_errors[i])

#     # each is now (n_frames, 3); compute 3×3 covariance
#     # cov_tri.append( np.cov(arr_tri, rowvar=False) )
#     # cov_cam.append( np.cov(arr_cam, rowvar=False) )
#     cov_tri.append(MinCovDet(support_fraction=0.75, random_state=0).fit(arr_tri).covariance_)
#     cov_cam.append(MinCovDet(support_fraction=0.75, random_state=0).fit(arr_cam).covariance_)

#     # print(f"Covariance of point {i} in triangulated points: {cov_tri[i]}")
#     # print(f"Covariance of point {i} in camera points: {cov_cam[i]}")
# # np.save('noise_model_chords.npz', sigmas_chords)
# # np.save('noise_model_cam.npz', cov_cam)
# # np.save('noise_model_tri.npz', cov_tri)
# # np.save('noise_model_detector.npz', covs2d)
# # np.save('noise_model_smoothing', robust_covariance)
# # np.save('noise_model_accel', robust_covariance)
# # np.save('noise_model_pcr', cov_pcr)
# np.save('noise_model_pnp', cov_pnp)

