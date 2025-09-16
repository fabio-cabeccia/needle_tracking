import os
import csv
import cv2
import numpy as np
import time
import rospy
import copy
import random
import threading 
import math
import PyKDL

from message_filters import Subscriber, ApproximateTimeSynchronizer
import tf_conversions.posemath as pm
from PyKDL import Frame, Rotation, Vector
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from scipy.spatial.transform import Rotation as R
# SCR Surgical Challenge Libraries
from surgical_robotics_challenge.simulation_manager import SimulationManager
from surgical_robotics_challenge.psm_arm import PSM
from surgical_robotics_challenge.kinematics.psmKinematics import PSMKinematicSolver
from surgical_robotics_challenge.scene import Scene
from surgical_robotics_challenge.camera import Camera
from surgical_robotics_challenge.ecm_arm import ECM
from surgical_robotics_challenge.utils.utilities import cartesian_interpolate_step, convert_mat_to_frame, convert_frame_to_mat

from ambf_client import Client

PI_2 = np.pi/2

def perp_frame(suture_frame: Frame,
               up_ref: np.ndarray = np.array([0., 0., 1.])) -> Frame:
    """
    Given a Frame whose col-2 of M is the suture direction,
    returns a Frame at the same p but with its x-axis ⟂ suture.
    """
    # 1) get your 4×4 and slice off the 3×3 rotation:
    H = convert_frame_to_mat(suture_frame)   # → shape (4,4)
    R0 = H[:3, :3]                           # → shape (3,3)

    # 2) extract & normalize the suture axis (col 2),
    #    but force into a 1D float array of length 3:
    v = np.asarray(R0[:, 2], dtype=float).reshape(3,)
    v /= np.linalg.norm(v)

    # 3) pick a non-collinear “up” and also force it 1D:
    r = np.asarray(up_ref, dtype=float).reshape(3,)
    if abs(r.dot(v)) > 0.9:
        r = np.array([0., 1., 0.], dtype=float)

    # 4) now the cross products will *always* work:
    u = np.cross(r, v)
    u /= np.linalg.norm(u)
    w = np.cross(v, u)

    # 5) build a fresh 3×3 matrix:
    R_new = np.column_stack((u, v, w))

    # 6) extract Z-Y-X Euler RPY from R_new:
    yaw   = np.arctan2(R_new[1,0], R_new[0,0])
    pitch = np.arcsin(-R_new[2,0])
    roll  = np.arctan2(R_new[2,1], R_new[2,2])

    # 7) reassemble into a PyKDL.Rotation:
    R_kdl = Rotation.RPY(roll, pitch, yaw)

    # 8) return the new Frame:
    return Frame(R_kdl, copy.deepcopy(suture_frame.p))

def enforce_limits(j_raw, lower_lims, upper_lims):
    num_joints = len(j_raw)
    j_limited = [0.0]*num_joints

    for idx in range(num_joints):
        min_lim = lower_lims[idx]
        max_lim = upper_lims[idx]
        j_limited[idx] = max(min_lim, min(j_raw[idx], max_lim))

    return j_limited

def gripper_to_yaw(T: Frame) -> Frame:
    # transform from gripper (tool tip) to yaw link
    offset = Frame(Rotation.RPY(0,0,0),
                   0.0 * Vector(0,0,-1))
    return T * offset \
           * Frame(Rotation.RPY(PI_2,0,0), Vector()) \
           * Frame(Rotation.RPY(0,-PI_2,0), Vector())

def yaw_to_gripper(T: Frame) -> Frame:
    # inverse of above
    return T \
           * Frame(Rotation.RPY(0,PI_2,0), Vector()) \
           * Frame(Rotation.RPY(-PI_2,0,0), Vector()) \
           * Frame(Rotation.RPY(0,0,0),
                   0.0 * Vector(0,0,1))

class ImageSub:
    def __init__(self, topic):
        self.msg = None
        rospy.Subscriber(topic, Image, self.callback)
    def callback(self, msg):
        self.msg = msg
    def get(self):
        return self.msg

class StereoRecorder:
    def __init__(self, left_topic, right_topic, scene, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        self.bridge  = CvBridge()
        self.scene   = scene
        self.out_dir = out_dir

        # 1) Get frame size
        first = rospy.wait_for_message(left_topic, Image)
        h, w = self.bridge.imgmsg_to_cv2(first, 'bgr8').shape[:2]

        # 2) Measure *wall-clock* FPS over a short window
        arrivals = []
        def buf_cb(msg):
            arrivals.append(time.time())

        tmp = rospy.Subscriber(left_topic, Image, buf_cb)
        rospy.sleep(6.0)   # ~6 s to gather samples
        tmp.unregister()

        if len(arrivals) >= 2:
            dt_wall = arrivals[-1] - arrivals[0]
            measured_fps = (len(arrivals) - 1) / dt_wall
        else:
            # fallback from your diagnostics: mean delta_wall = 0.0528 s → 18.94 Hz
            measured_fps = 1.0 / 0.0528

        self.fps = measured_fps
        rospy.loginfo(f"[StereoRecorder] Using wall-clock FPS = {self.fps:.2f}")

        # 3) VideoWriters at that FPS
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writerL = cv2.VideoWriter(os.path.join(out_dir, 'left.mp4'),
                                       fourcc, self.fps, (w, h))
        self.writerR = cv2.VideoWriter(os.path.join(out_dir, 'right.mp4'),
                                       fourcc, self.fps, (w, h))

        # 4) Diagnostics CSV
        self._last_write_wall = None
        self.diag_log = open(os.path.join(out_dir, 'timing_diagnostics.csv'), 'w', newline='')
        self.diag_writer = csv.writer(self.diag_log)
        self.diag_writer.writerow([
            'frame_idx', 'hdr_stamp', 'cb_enter', 'cb_exit',
            'delta_hdr', 'delta_wall', 'proc_time', 'pose_time'
        ])

        # 5) Init state
        if not (self.writerL.isOpened() and self.writerR.isOpened()):
            raise RuntimeError("VideoWriter open failed")

        self.poses     = []
        self.frame_idx = 0
        self.lock      = threading.Lock()
        self.recording = False

        # 6) Stereo synchronization
        subL = Subscriber(left_topic, Image)
        subR = Subscriber(right_topic, Image)
        ats = ApproximateTimeSynchronizer([subL, subR],
                                          queue_size=10,
                                          slop=0.01,
                                          allow_headerless=False)
        ats.registerCallback(self._on_stereo)

    def _on_stereo(self, left_msg, right_msg):
        if not self.recording:
            return

        # wall-time at callback entry
        t_enter = time.time()
        hdr      = left_msg.header.stamp.to_sec()

        # enforce our measured rate
        if self._last_write_wall is not None and \
           (t_enter - self._last_write_wall) < (1.0 / self.fps):
            return

        self._last_write_wall = t_enter

        # do the write + pose grab
        t0 = time.time()
        with self.lock:
            self.frame_idx += 1
            imgL = self.bridge.imgmsg_to_cv2(left_msg, 'bgr8')
            imgR = self.bridge.imgmsg_to_cv2(right_msg, 'bgr8')
            self.writerL.write(imgL)
            self.writerR.write(imgR)
            pose = self.scene._needle.get_pose()
            T1 = pm.toMatrix(pose)
            T2 = convert_frame_to_mat(pose)

            # only log if they differ beyond numerical noise
            if not np.allclose(T1, T2, atol=1e-6):
                np.set_printoptions(suppress=True, precision=4)
                print("❗ Pose mismatch detected:")
                print("measured_cp():")
                print(T1)
                print("get_pose():")
                print(T2)
        t1 = time.time()

        # record the flat pose + timestamp
        Tmat = convert_frame_to_mat(pose)
        flat = Tmat.flatten().tolist()
        self.poses.append((self.frame_idx, hdr, *flat))

        # log diagnostics
        prev = getattr(self, '_diag_prev', None)
        delta_hdr  = hdr - prev['hdr'] if prev else 0.0
        delta_wall = t_enter - prev['t_enter'] if prev else 0.0
        proc_time  = t1 - t0
        self.diag_writer.writerow([
            self.frame_idx,
            hdr,
            t_enter,
            time.time(),
            delta_hdr,
            delta_wall,
            proc_time,
            proc_time  # pose grab included here
        ])
        self._diag_prev = {'hdr': hdr, 't_enter': t_enter}

    def start(self):
        self.recording = True
        rospy.loginfo("[StereoRecorder] STARTED")

    def stop(self):
        self.recording = False
        rospy.loginfo("[StereoRecorder] STOPPED")
        # allow pending writes to flush

    def release(self):
        with self.lock:
            if self.writerL:
                self.writerL.release()
                self.writerL = None
            if self.writerR:
                self.writerR.release()
                self.writerR = None
        rospy.loginfo("[StereoRecorder] Writers released")

    def save_poses_csv(self, filename="needle_poses.csv"):
        header = ['frame','ts'] + [f'm{i}{j}' for i in range(4) for j in range(4)]
        path = os.path.join(self.out_dir, filename)
        with open(path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(self.poses)
        rospy.loginfo(f"[StereoRecorder] Saved {len(self.poses)} poses to {path}")

class SutureNode:
    def __init__(self):
        # initialize the node
        rospy.init_node('autonomous_suture')
        # ensure ROS callbacks ALWAYS run, even if main thread is busy
        spin_thread = threading.Thread(target=rospy.spin, daemon=True)
        spin_thread.start()

        time.sleep(0.5)

        # --- AMBF initialization ---
        self.simulation_manager = SimulationManager("pipeline_test")
        time.sleep(0.5)
        self.scene = Scene(self.simulation_manager)

        # --- Cameras and Camera Frame ---
        left_camera = Camera(self.simulation_manager, "/ambf/env/cameras/cameraL")
        right_camera = Camera(self.simulation_manager, "/ambf/env/cameras/cameraR")
        cam_frame = ECM(self.simulation_manager, "CameraFrame")

        # --- Coordinate Transformations ---
        # left camera to camera frame
        self.T_FL = pm.toMatrix(left_camera.get_T_c_w()) # pose of the left camera in 
        # right camera to camera frame
        self.T_FR = pm.toMatrix(right_camera.get_T_c_w())
        # camera frame to world frame
        self.T_WF = pm.toMatrix(cam_frame.get_T_c_w())

        # --- PSMs ---
        tool_id = 420006 # the tool id for the real psm
        self.psm_ks = PSMKinematicSolver(psm_type=tool_id, tool_id=tool_id)
        time.sleep(.2)
        # Get a handle to PSM1
        self.psm1 = PSM(self.simulation_manager, "psm1", add_joint_errors=False, tool_id=tool_id)
        self.init_psm1 = self.psm1.measured_jp()
        time.sleep(.2)
        # Get a handle  to PSM2
        self.psm2 = PSM(self.simulation_manager, "psm2", add_joint_errors=False, tool_id=tool_id)
        self.init_psm2 = self.psm2.measured_jp()
        time.sleep(.2)
        
        # --- Objects ---
        self.needle = self.simulation_manager.get_obj_handle('Needle')
        
        time.sleep(0.5)
        
        # --- Video Feed ---
        # Stereo images sub
        self.left_sub = ImageSub('/ambf/env/cameras/cameraL/ImageData')
        self.right_sub = ImageSub('/ambf/env/cameras/cameraR/ImageData')

        # Wait for first frame
        bridge = CvBridge()
        rospy.loginfo('Waiting for initial images...')

        while not (self.left_sub.get() and self.right_sub.get()):
            rospy.sleep(0.1)

        img = bridge.imgmsg_to_cv2(self.left_sub.get(), 'bgr8')
        h, w = img.shape[:2]
        size = (w, h)
        
        # Create the recorder
        self.recorder = StereoRecorder(
            left_topic  = '/ambf/env/cameras/cameraL/ImageData',
            right_topic = '/ambf/env/cameras/cameraR/ImageData',
            scene       = self.scene,
            out_dir     = 'dataset/dynamic/recordings/dist_35mm'
        )
        self.record_timer = None
        time.sleep(1.0)

        # Finally reset the world
        # print("Resetting the world")
        # self.world_handle.reset()
        # and place needle in starting position
        init_pose = convert_mat_to_frame(self.needle.get_pose())
        init_pose.p = Vector(init_pose.p[0]-0.03, init_pose.p[1]-0.015, init_pose.p[2])
        self.needle.set_pose(init_pose)
        time.sleep(1.0)

    def grasp_needle(
            self,
            grasp_arm: str,
            T_nINw: Frame,
            step=0.003,
            deadband=0.005
        ):
        ## offset of PSM
        offset_psm1 = Frame(Rotation.RPY(-np.pi / 2, np.deg2rad(90.0), 0.),
                            Vector(0.009973019361495972, -0.005215135216712952, 0.003237169608473778))

        offset_psm2 = Frame(Rotation.RPY(-np.pi / 2., 0., 0.),
                            Vector(0.009973019361495972, -0.005215135216712952, 0.003237169608473778))

        if grasp_arm == 'psm2':
            ### for psm 2
            T_psm_w_b = self.psm2.get_T_b_w()  # from world to PSM base
            T_psm_b_w = self.psm2.get_T_w_b()  # from PSM base to world
            psm2_pose_cp = self.psm2.measured_cp()
            psm2_pose = self.psm2.measured_jp()
            psm2_pose.append(0.0)
            mtx_tool_tip = self.psm_ks.compute_FK(psm2_pose, 7) ### FK to the tool tip
            mtx_tool_yaw = self.psm_ks.compute_FK(psm2_pose, 6) ### FK to the tool yaw link
            T_psm_yaw = convert_mat_to_frame(mtx_tool_yaw)
        else:
            #### for psm 1
            T_psm_w_b = self.psm1.get_T_b_w()  # from world to PSM base
            T_psm_b_w = self.psm1.get_T_w_b()  # from PSM base to world
            psm1_pose_cp = self.psm1.measured_cp()
            psm1_pose = self.psm1.measured_jp()
            psm1_pose.append(0.0)
            mtx_tool_tip = self.psm_ks.compute_FK(psm1_pose, 7)  ### FK to the tool tip
            mtx_tool_yaw = self.psm_ks.compute_FK(psm1_pose, 6)  ### FK to the tool yaw link
            T_psm_yaw = convert_mat_to_frame(mtx_tool_yaw)

        T_offset_w = Frame(Rotation.RPY(np.pi, 0.0, 0),
                                Vector(0.0, 0.0, 0.0))

        T_psmyaw_w = T_psm_w_b * T_psm_yaw * T_offset_w ## == TtInw

        if grasp_arm == 'psm2':
            T_needle_psmtip = offset_psm2
        else:
            T_needle_psmtip = offset_psm1

        time.sleep(0.5)
        done = False
        T_tINw = copy.deepcopy(T_psmyaw_w)
        print('Move to the desired pose')
        while not done:
            T_tINw_cmd = T_nINw * T_needle_psmtip.Inverse()
            T_delta, done = cartesian_interpolate_step(T_tINw, T_tINw_cmd, step, deadband)
            r_delta = T_delta.M.GetRPY()
            T_cmd = Frame()
            T_cmd.p = T_tINw.p + T_delta.p
            T_cmd.M = T_tINw.M * Rotation.RPY(r_delta[0], r_delta[1], r_delta[2])
            T_tINw = T_cmd
            T_move = yaw_to_gripper(T_psm_b_w * T_cmd * T_offset_w.Inverse())
            if grasp_arm == 'psm2':
                ### for psm 2
                self.psm2.servo_cp(T_move)
                self.psm2.set_jaw_angle(0.7)
            else:
                ### for psm 1
                self.psm1.servo_cp(T_move)
                self.psm1.set_jaw_angle(0.7)
            time.sleep(0.01)
        time.sleep(1)
        if grasp_arm == 'psm2':
            self.psm2.set_jaw_angle(0.0)
            time.sleep(0.1)
            self.psm2.set_jaw_angle(0.0)
            time.sleep(0.1)
            for i in range(100):
                self.psm2.set_jaw_angle(0.0)
                time.sleep(0.01)
        else:
            self.psm1.set_jaw_angle(0.2)
            time.sleep(0.1)
            self.psm1.set_jaw_angle(0.0)
            time.sleep(0.1)
            for i in range(100):
                self.psm1.set_jaw_angle(0.0)
                time.sleep(0.01)

        print("Done")
        time.sleep(1.0)

    def handover(
            self,
            receive_arm: str
        ):
        """
        receive_arm: 'psm1' or 'psm2'
        The other arm (giver) holds initially and then releases.
        """
        assert receive_arm in ('psm1', 'psm2'), "receive_arm must be 'psm1' or 'psm2'"
        # assign roles
        if receive_arm == 'psm1':
            psm_recv, psm_give, retreat_jp = self.psm1, self.psm2, self.init_psm2
        else:
            psm_recv, psm_give, retreat_jp = self.psm2, self.psm1, self.init_psm1

        # 0) record needle center + slight z‐bump
        T_center = convert_mat_to_frame(self.needle.get_pose())
        T_center.p = Vector(*T_center.p)
        T_center.p[2] += 0.0025

        # 1) RECEIVER approaches and grips while GIVER holds
        self.grasp_needle(
            grasp_arm = receive_arm,
            T_nINw = T_center,
            step = 0.005,
            deadband = 0.005
        )
        # close receiver jaw
        psm_recv.set_jaw_angle(0.7)
        time.sleep(0.2)
        # clamp fully
        for _ in range(50):
            psm_recv.set_jaw_angle(0.0)
            time.sleep(0.01)

        # 2) GIVER lets go and retreats
        psm_give.set_jaw_angle(0.5)
        time.sleep(0.2)
        # back away along local X of giver’s yaw‐link
        jp_g = psm_give.measured_jp(); jp_g.append(0.0)
        T_give_yaw_w = psm_give.get_T_w_b() * \
                    convert_mat_to_frame(self.psm_ks.compute_FK(jp_g, 6))
        retreat = Frame(Rotation.RPY(0,0,0), Vector(-0.02,0,0))
        T_retreat = T_give_yaw_w * retreat
        psm_give.servo_cp(psm_give.get_T_b_w() * T_retreat)
        time.sleep(0.5)

        # 3) teleport giver back above original center
        # above = Frame(
        #     T_center.M,
        #     T_center.p + Vector(0,0,0.05)
        # )
        # psm_give.servo_cp(psm_give.get_T_b_w() * above)
        psm_give.servo_jp(retreat_jp)
        time.sleep(0.5)

        rospy.loginfo(f"Handover complete: {receive_arm} holds, "
                    f"{'psm2' if receive_arm=='psm1' else 'psm1'} returned above.")

    def random_trajectory(
        self,
        grasp_arm: str,
        T_center: Frame,
        num_steps: int,
        trans_range: float,
        rot_range: float,
        z_up: float,
        z_down: float,
        step: float,
        deadband: float,
        init_lift: bool,
        min_clearance: float = 0.04,   # 2cm minimum
        min_angle_deg: float = 60.0
    ):
        assert grasp_arm in ('psm1', 'psm2'), "grasp_arm must be 'psm1' or 'psm2'"
        self.needle.set_force([0,0,0])
        self.needle.set_torque([0,0,0])
        # Select the right PSM and offsets
        if grasp_arm == 'psm2':
            psm = self.psm2
            T_needle_psmtip = Frame(Rotation.RPY(-np.pi / 2., 0., 0.),
                        Vector(0.009973, -0.005215, 0.003237))
        else:
            psm = self.psm1
            T_needle_psmtip = Frame(Rotation.RPY(-np.pi / 2., np.deg2rad(90.), 0.),
                        Vector(0.009973, -0.005215, 0.003237))

        ### needed transforms
        T_psm_w_b = psm.get_T_b_w()  # from world to PSM base
        T_psm_b_w = psm.get_T_w_b()  # from PSM base to world
        psm_pose_cp = psm.measured_cp()
        psm_pose = psm.measured_jp()
        psm_pose.append(0.0)
        mtx_tool_tip = self.psm_ks.compute_FK(psm_pose, 7) ### FK to the tool tip
        mtx_tool_yaw = self.psm_ks.compute_FK(psm_pose, 6) ### FK to the tool yaw link
        T_psm_yaw = convert_mat_to_frame(mtx_tool_yaw)

        T_offset_w = Frame(Rotation.RPY(np.pi, 0.0, 0),
                                Vector(0.0, 0.0, 0.0))
        T_psmyaw_w = T_psm_w_b * T_psm_yaw * T_offset_w
        time.sleep(0.5)

        # Initial lift if requested
        if init_lift:
            # compute current tool-tip pose in world
            T_lift = copy.deepcopy(self.needle.get_pose())
            T_lift.p = Vector(T_lift.p[0], T_lift.p[1], T_lift.p[2]+0.045)
            T_tINw = copy.deepcopy(T_psmyaw_w)
            done = False
            while not done:
                T_tINw_cmd = T_lift * T_needle_psmtip.Inverse()
                T_delta, done = cartesian_interpolate_step(T_tINw, T_tINw_cmd, step, deadband)
                r_delta = T_delta.M.GetRPY()
                T_cmd = Frame()
                T_cmd.p = T_tINw.p + T_delta.p
                T_cmd.M = T_tINw.M * Rotation.RPY(r_delta[0], r_delta[1], r_delta[2])
                T_tINw = T_cmd
                T_move = yaw_to_gripper(T_psm_b_w * T_cmd * T_offset_w.Inverse())
                psm.servo_cp(T_move)
                time.sleep(0.01)
            print('[RandomWalk] Initial Lift Completed.')
            time.sleep(1.0)

        # Random walk
        for _ in range(num_steps):
            psm_pose = psm.measured_jp()
            psm_pose.append(0.0)
            mtx_tool_tip = self.psm_ks.compute_FK(psm_pose, 7) ### FK to the tool tip
            mtx_tool_yaw = self.psm_ks.compute_FK(psm_pose, 6) ### FK to the tool yaw link
            T_psm_yaw = convert_mat_to_frame(mtx_tool_yaw)
            T_psmyaw_w = T_psm_w_b * T_psm_yaw * T_offset_w
            curr_needle_pose = self.needle.get_pose()

            # sample random offset around T_center
            while True:
                # 1) sample your random delta exactly as before
                if grasp_arm == 'psm2':
                    dx   = random.uniform(-trans_range, trans_range)
                    dy   = random.uniform(-trans_range, trans_range)
                    dz   = random.uniform(z_down, z_up)
                else:
                    dx   = random.uniform(trans_range, trans_range)
                    dy   = random.uniform(-trans_range, trans_range)
                    dz   = random.uniform(z_down, z_up)
                dr   = random.uniform(-rot_range, rot_range)
                dp   = random.uniform(-rot_range, rot_range)
                dyaw = random.uniform(-rot_range, rot_range)

                # 2) build the candidate needle Frame
                T_nINw = Frame(
                    curr_needle_pose.M * Rotation.RPY(dr, dp, dyaw),
                    T_center.p + Vector(dx, dy, dz)
                )

                # 3) compute the PSM tip’s world pose if you drove to T_nINw
                T_tgt_psm_w = T_nINw * T_needle_psmtip.Inverse()
                T_psm_tip_w = T_psm_b_w * T_tgt_psm_w * T_offset_w.Inverse()
                
                # 4a) distance check
                needle_tip = curr_needle_pose.p
                tip_pos     = T_psm_tip_w.p
                if (tip_pos - needle_tip).Norm() < min_clearance:
                    continue  # reject, too close

                # 4b) angle check: get PSM tool Z-axis in world
                tool_z = T_psm_tip_w.M.UnitZ()
                vec_to_needle = (needle_tip - tip_pos)
                vec_to_needle = vec_to_needle / vec_to_needle.Norm()
                dot = PyKDL.dot(tool_z, vec_to_needle)
                # 5) clamp into [-1,1] to avoid NaNs from floating-point fluffs
                dot = max(-1.0, min(1.0, dot))
                # 6) get the angle in degrees
                angle = math.degrees(math.acos(dot))
                if angle < min_angle_deg:
                    continue  # reject, would occlude
                # passed both tests → accept this sample
                break

            # now build the target frame, which should have .p equal to T_center, and
            # .M equal to the current needle's orientation

            T_nINw = Frame(
                curr_needle_pose.M * Rotation.RPY(dr, dp, dyaw),
                T_center.p + Vector(dx, dy, dz)
            )
            T_tINw = copy.deepcopy(T_psmyaw_w)
            done = False
            
            while not done:
                T_tINw_cmd = T_nINw * T_needle_psmtip.Inverse()
                T_delta, done = cartesian_interpolate_step(T_tINw, T_tINw_cmd, 0.008, 0.01)
                r_delta = T_delta.M.GetRPY()
                T_cmd = Frame()
                T_cmd.p = T_tINw.p + T_delta.p
                T_cmd.M = T_tINw.M * Rotation.RPY(r_delta[0], r_delta[1], r_delta[2])
                T_tINw = T_cmd
                T_move = yaw_to_gripper(T_psm_b_w * T_cmd * T_offset_w.Inverse())
                psm.servo_cp(T_move)
                psm.set_jaw_angle(0.0)
                time.sleep(0.1)
            # small pause between steps
            time.sleep(0.3)

        rospy.loginfo(f"Random exploration complete: {num_steps} steps.")

    def random_trajectory_needle(
        self,
        T_center: Frame,
        num_steps: int,
        trans_range: float,
        rot_range: float
    ):
        # Random walk
        for _ in range(num_steps):
            curr_needle_pose = self.needle.get_pose()
            needle_matrix = pm.toMatrix(curr_needle_pose)
            z = needle_matrix[3, 3]

            # sample random offset around T_center
            # 1) sample your random delta exactly as before
            dx   = random.uniform(-trans_range, trans_range)
            dy   = random.uniform(-trans_range, trans_range)
            dz   = random.uniform(0.001, 0.002)
            dr   = random.uniform(-rot_range, rot_range)
            dp   = random.uniform(-rot_range, rot_range)
            dyaw = random.uniform(-rot_range, rot_range)

            T_nINw = Frame(
                curr_needle_pose.M * Rotation.RPY(dr, dp, dyaw),
                T_center.p + Vector(dx, dy, -0.0025)
            )
            done = False
            T_tINw = curr_needle_pose

            while not done:
                T_tINw_cmd = T_nINw
                T_delta, done = cartesian_interpolate_step(T_tINw, T_tINw_cmd, 0.01, 0.05)
                r_delta = T_delta.M.GetRPY()
                T_cmd = Frame()
                T_cmd.p = T_tINw.p + T_delta.p
                T_cmd.M = T_tINw.M * Rotation.RPY(r_delta[0], r_delta[1], r_delta[2])
                T_tINw = T_cmd
                T_move = T_cmd
                self.needle.set_pose(T_move)
                time.sleep(0.1)
            # small pause between steps
            time.sleep(0.3)

        rospy.loginfo(f"Random exploration complete: {num_steps} steps.")

    def place_needle(
            self,
            grasp_arm: str,
            T_place: Frame,
            step: float = 0.005,
            deadband: float = 0.005
        ):
        """
        Moves the specified PSM to a previously recorded grasp pose.

        grasp_arm: "psm1" or "psm2" — is holding the needle.
        T_place: Frame of the needle’s center at the start of the simulation.
        step / deadband: parameters for cartesian_interpolate_step().
        jaw_closed: the jaw angle that corresponds to “fully closed” (default 0.0).
        """
        assert grasp_arm in ("psm1", "psm2")
        # --- pick the right arm + offset ---
        offset_psm1 = Frame(Rotation.RPY(-np.pi/2, np.deg2rad(90), 0),
                            Vector(0.009973019361495972, -0.005215135216712952, 0.003237169608473778))
        offset_psm2 = Frame(Rotation.RPY(-np.pi/2, 0, 0),
                            Vector(0.009973019361495972, -0.005215135216712952, 0.003237169608473778))

        if grasp_arm == "psm2":
            psm = self.psm2
            offset = offset_psm2
            init_jp = self.init_psm2
        else:
            psm = self.psm1
            offset = offset_psm1
            init_jp = self.init_psm1

        # --- compute transforms ---
        T_psm_w_b = psm.get_T_b_w()   # world → PSM-base
        T_psm_b_w = psm.get_T_w_b()   # PSM-base → world

        # current yaw-link in world
        jp = psm.measured_jp(); jp.append(0.0)
        T_yaw_b = convert_mat_to_frame(self.psm_ks.compute_FK(jp, 6))
        T_yaw_w = T_psm_b_w * T_yaw_b

        # we’ll drive the yaw-link from T_current → T_target in its own frame
        T_current = T_yaw_w

        # compute the *target* yaw-link frame that yields the desired needle center:
        #   T_yaw_w_target * offset = T_grasp_center_w
        # ⇒ T_yaw_w_target = T_grasp_center_w * offset⁻¹
        T_yaw_w_target = T_place * offset.Inverse()

        # --- interpolate smoothly to the grasp pose ---
        done = False
        while not done:
            T_delta, done = cartesian_interpolate_step(
                T_current, T_yaw_w_target, step, deadband
            )
            # build next in yaw-link space
            dr, dp, dyaw = T_delta.M.GetRPY()
            T_next = Frame(
                T_current.M * Rotation.RPY(dr, dp, dyaw),
                T_current.p + T_delta.p
            )

            # map yaw-link → gripper and send
            T_move = yaw_to_gripper(T_next)
            psm.servo_cp(T_psm_w_b * T_move)

            # hold jaw closed
            psm.set_jaw_angle(0.0)

            T_current = T_next
            time.sleep(0.01)

        # final settle
        time.sleep(0.2)
        # leave needle
        psm.set_jaw_angle(0.7)
        time.sleep(0.5)
        # reset psm initial joint position
        psm.servo_jp(init_jp)

        rospy.loginfo(f"{grasp_arm} returned to grasp pose and jaw closed.")

    def run(self,
            grasp_arm,
            grasp_pose,
            explore_center_pose,
            t_dict
            ):
        self.needle.set_force([0,0,0])
        self.needle.set_torque([0,0,0])

        rospy.loginfo('Starting autonomous suture')
        self.grasp_needle(grasp_arm, grasp_pose)
        self.random_trajectory(grasp_arm, explore_center_pose, 
                               t_dict['n_steps'], t_dict['t_range'], t_dict['r_range'],
                               t_dict['z_up'], t_dict['z_down'], t_dict['step'], t_dict['deadband'],
                               t_dict['init_lift'])
        time.sleep(0.5)
        # self.handover(
        #     'psm1' if grasp_arm == 'psm2' else 'psm2'
        # )
        # grasp_arm = 'psm1'
        # time.sleep(0.5)
        # self.random_trajectory(grasp_arm, explore_center_pose, 
        #                        t_dict['n_steps'], t_dict['t_range'], t_dict['r_range'],
        #                        t_dict['z_up'], t_dict['z_down'], t_dict['step'], t_dict['deadband'],
        #                        t_dict['init_lift'])
        # time.sleep(0.5)
        # self.handover(
        #     'psm2' if grasp_arm == 'psm2' else 'psm1'
        # )
        # grasp_arm = 'psm2'
        # time.sleep(0.5)
        # self.place_needle('psm2', grasp_pose)

        rospy.loginfo('Recording complete')
        rospy.loginfo('Starting autonomous suture')

    def run_needle_only(self,explore_center_pose, t_dict):
        print('Starting to move needle.')
        self.needle.set_force([0,0,0])
        self.needle.set_torque([0,0,0])
        self.random_trajectory_needle(explore_center_pose, 
                               t_dict['n_steps'], t_dict['t_range'], t_dict['r_range'])
        time.sleep(0.5)
        rospy.loginfo('Recording complete')

    def run_and_record(
            self,
            grasp_needle: str,
            grasp_pose: Frame,
            explore_center_pose: Frame,
            t_dict: dict
        ):
        self.recorder.start()

        # 2) execute the full motion (blocking until done)
        rospy.loginfo("[SutureNode] Running autonomous suture sequence...")
        self.run(grasp_needle, grasp_pose, explore_center_pose, t_dict)
        # self.run_needle_only(explore_center_pose, t_dict)

        # 3) immediately stop and save
        self.recorder.stop()
        self.recorder.release()
        self.recorder.save_poses_csv()
        rospy.loginfo("[SutureNode] Recording complete.")

        # optionally return poses for error‐checking
        return self.recorder.poses

    def single_suture_keypoints(self, entry):
        # --- Trajectory list
        T = []

        # --- Initial poses
        needle_pose = self.needle.get_pose()
        entry_pose = entry

        # --- Initial needle offset
        T1 = copy.deepcopy(needle_pose)
        T1.p = Vector(T1.p[0], T1.p[1], T1.p[2]+0.05) # 5cm over
        T.append(T1)

        # --- Suture entry alignment
        aligned = perp_frame(entry_pose)
        T2 = copy.deepcopy(entry_pose)
        T2.M = aligned.M
        T2.p = aligned.p   # same point, new orientation
        T.append(T2)
        # T2.p = Vector(T2.p[0]-0.005, T2.p[1], T2.p[2]+0.01)
        # T2.M = T1.M * Rotation.RPY(np.deg2rad(-90.0), 
        #                         np.deg2rad(30.0), 
        #                         np.deg2rad(0.0))
        
        return T
        # --- Suture entry approach
        T3 = copy.deepcopy(T2)
        T3.p = Vector(T3.p[0]+0.015, T3.p[1], T3.p[2])
        T3.M = T3.M * Rotation.RPY(np.deg2rad(0.0), 
                                np.deg2rad(0.0), 
                                np.deg2rad(-25.0))
        T.append(T3)

        # --- Rotation
        # 4) rotate through the exit
        # delta_p = 0.001
        # delta_r = np.deg2rad(5)
        # for i in range(20):
        #     # start each iteration from T3, then step
        #     Ti = copy.deepcopy(T3)
        #     Ti.p = Vector(T3.p[0] + (i+1)*delta_p,
        #                 T3.p[1],
        #                 T3.p[2] + (i+1)*delta_p)
        #     Ti.M = T3.M * Rotation.RPY(0, -(i+1)*delta_r, 0.0)
        #     T.append(Ti)

        return T

    def execute_trajectory(self, grasp_arm, T):
        # --- Initialization ---
        assert grasp_arm in ('psm1', 'psm2'), "grasp_arm must be 'psm1' or 'psm2'"
        self.needle.set_force([0,0,0])
        self.needle.set_torque([0,0,0])
        # Select the right PSM and offsets
        if grasp_arm == 'psm2':
            psm = self.psm2
            T_needle_psmtip = Frame(Rotation.RPY(-np.pi / 2., 0., 0.),
                        Vector(0.009973, -0.005215, 0.003237))
        else:
            psm = self.psm1
            T_needle_psmtip = Frame(Rotation.RPY(-np.pi / 2., np.deg2rad(90.), 0.),
                        Vector(0.009973, -0.005215, 0.003237))

        ### needed transforms
        T_psm_w_b = psm.get_T_b_w()  # from world to PSM base
        T_psm_b_w = psm.get_T_w_b()  # from PSM base to world
        T_offset_w = Frame(Rotation.RPY(np.pi, 0.0, 0),
                                Vector(0.0, 0.0, 0.0))

        for T_nINw in T:
            psm_pose = psm.measured_jp()
            psm_pose.append(0.0)
            mtx_tool_tip = self.psm_ks.compute_FK(psm_pose, 7) ### FK to the tool tip
            mtx_tool_yaw = self.psm_ks.compute_FK(psm_pose, 6) ### FK to the tool yaw link
            T_psm_yaw = convert_mat_to_frame(mtx_tool_yaw)
            T_psmyaw_w = T_psm_w_b * T_psm_yaw * T_offset_w
            T_tINw = copy.deepcopy(T_psmyaw_w)
            done = False
            
            while not done:
                T_tINw_cmd = T_nINw * T_needle_psmtip.Inverse()
                T_delta, done = cartesian_interpolate_step(T_tINw, T_tINw_cmd, 0.01, 0.005)
                r_delta = T_delta.M.GetRPY()
                T_cmd = Frame()
                T_cmd.p = T_tINw.p + T_delta.p
                T_cmd.M = T_tINw.M * Rotation.RPY(r_delta[0], r_delta[1], r_delta[2])
                T_tINw = T_cmd
                T_move = yaw_to_gripper(T_psm_b_w * T_cmd * T_offset_w.Inverse())
                psm.servo_cp(T_move)
                psm.set_jaw_angle(0.0)
                time.sleep(0.1)
            time.sleep(0.5)

    def move_object_to_frame(
                        self,
                        obj,          # a SimulationObject
                         T_target:Frame,
                         max_trans=0.005,
                         max_rot=0.01,
                         deadband=0.001):
        """
        Generic Cartesian servo of *any* SimulationObject's 'pose'
        until its tip/control‐point matches T_target.
        """
        done = False

        # Read its current pose
        T_curr = obj.get_pose()
        if isinstance(T_curr, (np.matrix, np.ndarray)):
            T_curr = convert_mat_to_frame(T_curr)
        N = 0
        while not done and not rospy.is_shutdown():
            N += 1
            # 1) Compute 6‑DOF step
            T_step, done = cartesian_interpolate_step(T_curr, T_target,
                                                    max_delta=max_trans,
                                                    deadband=deadband)
            # 2) Integrate
            dp = T_step.p
            dr = T_step.M.GetRPY()
            T_curr = Frame(
                T_curr.M * Rotation.RPY(*dr),
                T_curr.p + dp
            )
            # 3) Send it
            obj.set_pose(T_curr)
            time.sleep(0.005)
            if N > 15000:
                print('Timeout')
                break
            
        # release control
        time.sleep(0.2)

if __name__=='__main__':
    try:
        # rospy.init_node('autonomous_suture_with_record', anonymous=True)
        time.sleep(0.5)

        node = SutureNode()
        time.sleep(1.0)

        grasp_needle        = 'psm2'
        grasp_pose          = node.needle.get_pose()
        entry               = node.simulation_manager.get_obj_handle("phantom/Entry1")
        explore_center_pose = entry.get_pose()
        explore_center_pose.p = Vector(explore_center_pose.p[0], explore_center_pose.p[1], explore_center_pose.p[2]+0.02)
        t_dict = {
            'n_steps':   10,
            't_range':   0.015,
            'r_range':   np.deg2rad(45),
            'z_up': 0.005,
            'z_down': 0.0,
            'step': 0.001,
            'deadband': 0.003,
            'init_lift': True
        }

        poses = node.run_and_record(
            grasp_needle,
            grasp_pose,
            explore_center_pose,
            t_dict
        )

        transformations = {
            'T_FL': node.T_FL,
            'T_FR': node.T_FR,
            'T_WF': node.T_WF
        }
        # np.savez('camera_calibrations/transformations_straight.npz', **transformations)

        rospy.loginfo(f"Recorded {len(poses)} frames.")
    except rospy.ROSInterruptException:
        pass