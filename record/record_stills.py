import json
import cv2
import numpy as np
import time
import tf
import tf.transformations
import tf_conversions.posemath as pm
import message_filters
import rospy
import random 
import pickle
import matplotlib.pyplot as plt
import open3d as o3d

from PyKDL import *
from copy import deepcopy
from cv_bridge import CvBridge, CvBridgeError
from surgical_robotics_challenge.simulation_manager import SimulationManager
from surgical_robotics_challenge.ecm_arm import ECM
from surgical_robotics_challenge.units_conversion import SimToSI
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import Pose, Point, Quaternion
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
from numpy.linalg import inv
from surgical_robotics_challenge.scene import Scene
from surgical_robotics_challenge.camera import Camera
from ambf_client import Client
from surgical_robotics_challenge.simulation_manager import SimulationManager
from surgical_robotics_challenge.utils.jnt_control_gui import JointGUI
from std_srvs.srv import Trigger, TriggerResponse
from std_srvs.srv import Trigger, TriggerResponse
from typing import Tuple, List, Dict, Any

np.set_printoptions(precision=3, suppress=True)

def generate_random_pose(init_pose):
    # Convert pose to a message form (geometry_msgs/Pose) if needed
    t = init_pose[:3, 3]

    # ---- Randomize Translation ----
    delta_tx = random.uniform(-0.02, 0.02)  # ±1cm
    delta_ty = random.uniform(-0.015, 0.015)
    delta_tz = random.uniform(0.002, 0.01)    # between 0 and +7mm
    t_new = t + np.array([delta_tx, delta_ty, delta_tz])
    
    # ---- Randomize Each Euler angle ----
    # Generate individual rotations for roll (X), pitch (Y), and yaw (Z)
    roll  = np.deg2rad(random.uniform(-90, 90))
    pitch = np.deg2rad(random.uniform(-90, 90))
    yaw   = np.deg2rad(random.uniform(-90, 90))
    
    # Compute individual rotation matrices
    R_roll, _  = cv2.Rodrigues(np.array([roll, 0, 0]))
    R_pitch, _ = cv2.Rodrigues(np.array([0, pitch, 0]))
    R_yaw, _   = cv2.Rodrigues(np.array([0, 0, yaw]))
    
    # Combine rotations in a set order (e.g. roll then pitch then yaw)
    R_new = R_yaw.dot(R_pitch).dot(R_roll)
    
    # Construct new 4x4 pose.
    T = np.eye(4)
    T[:3, :3] = R_new
    T[:3, 3] = t_new
    
    # Convert to the desired format (e.g. using tf_conversions.posemath)
    # Here we assume pm.fromMatrix converts a 4x4 matrix to a Pose type.
    return pm.fromMatrix(T)

class DatasetPipeline:
    def __init__(self, scene: Scene, transformations: Dict, intrinsics: Dict, ideal: bool):
        
        # --- Needle Canonical model ---
        self.mesh_path = "Needle.OBJ"
        # Load and visualize mesh

        # --- Simulation Scene ---
        self.scene = scene
        
        # ros-to-opencv bridge
        self.bridge = CvBridge()
        
        # --- Image Topic Subscribers ---
        self.left_img_sub = message_filters.Subscriber('/ambf/env/cameras/cameraL/ImageData', Image)
        self.right_img_sub = message_filters.Subscriber('/ambf/env/cameras/cameraR/ImageData', Image)

        # --- Transformation matrices ---
        # left camera to camera frame
        self.T_FL = transformations['T_FL'] # pose of the left camera in 
        # right camera to camera frame
        self.T_FR = transformations['T_FR']
        # camera frame to world frame
        self.T_WF = transformations['T_WF'] # pose of the camera frame in world frame
        # left camera to world frame
        self.T_WL = self.T_WF.dot(self.T_FL)
        # right camera to world frame
        self.T_WR = self.T_WF.dot(self.T_FR)
        # right camera to left camera
        self.T_LR = inv(self.T_FL).dot(self.T_FR)

        # --- Camera Intrinsics ---
        # intrinsic camera parameters
        self.K_C = intrinsics['K_c'] 
        self.dist_C = intrinsics['dist_c'] if intrinsics['dist_c'] else None # distortion coefficients
        # Fundamental matrix 
        self.F = np.array([[0, 1, 0, 0], [0, 0, -1, 0], [-1, 0, 0, 0], [0, 0, 0, 1]])

        # --- Dataset ---
        self.dataset = []
    
        # synchronize image messages
        ts = message_filters.ApproximateTimeSynchronizer([self.left_img_sub, self.right_img_sub], 10, 0.1)
        ts.registerCallback(self.image_callback)

        
        # --- Ideal scenario (no noise) flag
        self.ideal = ideal
        # ====== NEW: Flag to trigger image capture ======
        self.new_pose_received = False

        # ====== NEW: Define a ROS service "capture_image" to trigger saving ======
        self.save_service = rospy.Service('capture_image', Trigger, self.handle_capture_image)

        rospy.sleep(0.5)
    
    # ---------- IMAGE CALLBACKS ----------
    def handle_capture_image(self, req):
        """
        This service handler is called when the pose generator sends an update signal.
        It simply sets a flag so that the next synchronized image pair is saved.
        """
        self.new_pose_received = True
        rospy.loginfo("Capture signal received. Waiting for next image pair...")
        # The service immediately returns an acknowledgment.
        return TriggerResponse(success=True, message="Image capture triggered.")

    def image_callback(self, left_msg, right_msg):
        # ====== NEW: Only process images if new_pose_received is set ======
        if not self.new_pose_received:
            return
        try:
            # Convert ROS Image messages to OpenCV images
            left_frame = self.bridge.imgmsg_to_cv2(left_msg, "bgr8")
            right_frame = self.bridge.imgmsg_to_cv2(right_msg, "bgr8")
        except CvBridgeError as e:
            rospy.logerr("CvBridge Error: {}".format(e))
            return
        
        # -------------------------------------------------------------------------
        # 1. Compute Camera and Needle Transformations
        # -------------------------------------------------------------------------
        # existing transforms: T_FL, T_FR, T_WF, T_LR, F
        
        # needle pose in world coordinate system
        T_WN = pm.toMatrix(self.scene.needle_measured_cp())
        
        # needle pose in left camera system
        T_LN = inv(self.T_WL).dot(T_WN)
        # needle pose in right camera system defined w.r.t. left camera
        T_RN = inv(self.T_LR).dot(T_LN)
        
        # needle pose in left camera system expressed in opencv convention. Only used to project ground
        # truth points
        T_LN_CV2 = self.F.dot(T_LN)

        # -------------------------------------------------------------------------
        # 2. Define the Camera Intrinsics and Build Projection Matrices
        # -------------------------------------------------------------------------
        # Right camera: derive the projection matrix from the calibrated relative transform. Note that since Left camera is considered the origin,
        # we want to invert T_LR, so that it becomes T_RL, i.e. left -> right mapping.
        T_RL_CV2 = self.F.dot(inv(self.T_LR)).dot(inv(self.F))

        # Left camera (reference): projection matrix P_left = K [I | 0]
        P_left = self.K_C @ np.hstack((np.eye(3), np.zeros((3, 1))))
        # Right camera: projection matrix P_right = K [R | t], defined w.r.t. left camera
        P_right = self.K_C @ T_RL_CV2[:3, :]


        # -------------------------------------------------------------------------
        # 3. Generate Needle Keypoints (in Needle Local Coordinates)
        # -------------------------------------------------------------------------
        # arc of 8 points in this case
        eps = 0.0
        theta = np.linspace(np.pi/3 + eps, np.pi - eps, num=10).reshape((-1, 1))
        radius = 0.01018  / SimToSI.linear_factor  
        # keypoints in the needle local coordinate system (lying on the XY-plane, Z=0)
        kps3d_local = np.hstack((radius * np.cos(theta),
                                radius * np.sin(theta),
                                np.zeros_like(theta)))  # shape: (8, 3)

        # -------------------------------------------------------------------------
        # 4. Project points into the images (Simulation Ground Truth)
        # -------------------------------------------------------------------------
        # convert the points to the left camera coordinate system. 
        kps3d_local_h = np.hstack((kps3d_local, np.ones((kps3d_local.shape[0], 1)))).T  # 4xN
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
            self.K_C,
            self.dist_C if self.dist_C is not None else np.float32([0, 0, 0, 0, 0]),
        )
        # right
        rvec_r, _ = cv2.Rodrigues(T_RL_CV2[:3, :3])
        tvec_r = T_RL_CV2[:3, 3]
        kps2d_r, _ = cv2.projectPoints(
            kps3d_left,
            rvec_r,
            tvec_r,
            self.K_C,
            self.dist_C if self.dist_C is not None else np.float32([0, 0, 0, 0, 0]),
        )

        # -------------------------------------------------------------------------
        # 5. Get segmentation masks
        # -------------------------------------------------------------------------

        # -------------------------------------------------------------------------
        # 6. Save current dataset entry
        # -------------------------------------------------------------------------
        data_item = {
            'left_img': left_frame,
            'right_img': right_frame,
            'P_left': np.hstack((np.eye(3), np.zeros((3, 1)))),
            'P_right': T_RL_CV2[:3, :],
            'keypoints_left': kps2d_l,
            'keypoints_right': kps2d_r,
            'keypoints_3d': kps3d_left, # expressed with left camera as origin
            'T_LN_CV2': T_LN_CV2,  # 6DoF needle pose expressed in left camera reference system
        }
        self.dataset.append(data_item)
        # ====== NEW: Reset flag after capture ======
        self.new_pose_received = False

def main():
    # --- Node Initialization ---
    rospy.init_node('dataset_pipeline_test')

    # --- AMBF initialization ---
    simulation_manager = SimulationManager("pipeline_test")
    time.sleep(0.5)
    scene = Scene(simulation_manager)

    # --- Cameras and Camera Frame ---
    left_camera = Camera(simulation_manager, "/ambf/env/cameras/cameraL")
    right_camera = Camera(simulation_manager, "/ambf/env/cameras/cameraR")
    cam_frame = ECM(simulation_manager, "CameraFrame")

    # --- Coordinate Transformations ---
    # left camera to camera frame
    T_FL = pm.toMatrix(left_camera.get_T_c_w()) # pose of the left camera in 
    # right camera to camera frame
    T_FR = pm.toMatrix(right_camera.get_T_c_w())
    # camera frame to world frame
    T_WF = pm.toMatrix(cam_frame.get_T_c_w()) 
    

    transformations = {
        'T_FL': T_FL,
        'T_FR': T_FR,
        'T_WF': T_WF
    }

    np.savez('camera_calibrations/straight_35mm.npz', **transformations)
    # --- Camera Intrinsics ---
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

    intrinsics = {
        'K_c': K,
        'dist_c': None  # No distortion coefficients for this test
    }

    needle = scene._needle
    init_pose = pm.toMatrix(scene.entry1_measured_cp())

    pipeline = DatasetPipeline(scene, transformations, intrinsics, False)
    rospy.wait_for_service('capture_image')
    capture_image = rospy.ServiceProxy('capture_image', Trigger)
    
    rate = rospy.Rate(0.5)  # generate new pose every 2 seconds, adjust as needed
    cv2.namedWindow("Keypress", cv2.WINDOW_NORMAL)
    cv2.imshow("Keypress", np.zeros((100, 100), dtype=np.uint8))
    n_iterations = 100

    for i in range(n_iterations):
        # Generate a new random pose for the needle.
        new_pose = generate_random_pose(init_pose)
        rospy.loginfo("New pose generated:\n")
        # Do not change the pose continuously until the key is pressed.
        # Instead, continuously send the same new_pose to keep the needle fixed.
        rospy.loginfo("Sending new pose continuously. Press 'c' in the Keypress window to capture the image pair.")
        # Continuously command the new pose until the capture key is pressed.
        while True:
            # Continuously command the needle to stay at new_pose
            needle.set_pose(new_pose)
            # Check for key press in the OpenCV window.
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c'):
                rospy.loginfo("Key 'c' pressed. Capturing image pair.")
                break

        # Once the key is pressed, trigger the pipeline service to capture the images.
        try:
            resp = capture_image()
            if resp.success:
                rospy.loginfo("Capture service ack: %s", resp.message)
            else:
                rospy.logwarn("Capture service negative ack: %s", resp.message)
        except rospy.ServiceException as e:
            rospy.logerr("Service call failed: %s", e)
        
        # Optional: short pause before the next iteration.
        rospy.sleep(1.0)
    
    cv2.destroyAllWindows()
    rospy.loginfo("Test pipeline complete. Shutting down in 2 seconds...")
    rospy.sleep(2.0)

    
    with open("dataset/static/dist_35mm/dataset_static_35mm.pkl", "wb") as f:
        pickle.dump(pipeline.dataset, f)

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException as e:
        print(e)



