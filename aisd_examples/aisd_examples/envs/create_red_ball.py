import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
import cv2
import numpy as np
from cv_bridge import CvBridge
import gymnasium as gym
from gymnasium import spaces

class RedBall(Node):
    def __init__(self):
        print("Initializing RedBall node")
        super().__init__('redball')
        self.publisher_ = self.create_publisher(Twist, '/cmd_vel', 10)
        self.image_publisher_ = self.create_publisher(Image, 'target_redball', 10)
        self.subscription = self.create_subscription(
            Image, '/custom_ns/camera1/image_raw', self.image_callback, 10)
        self.stop_subscription = self.create_subscription(
            Bool, '/stop_status', self.stop_callback, 10)
        self.redball_position = 320
        self.stop = False
        self.image = None
        self.br = CvBridge()
        print("RedBall node initialized")

    def image_callback(self, msg):
        print("Received image message")
        self.image = msg
        cv_image = self.br.imgmsg_to_cv2(self.image, desired_encoding='bgr8')
        hsv_conv_img = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)
        lower_red1 = np.array([0, 80, 30])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 80, 30])
        upper_red2 = np.array([180, 255, 255])
        mask1 = cv2.inRange(hsv_conv_img, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv_conv_img, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(mask1, mask2)
        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            largest_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_contour) > 100:
                M = cv2.moments(largest_contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    self.redball_position = cx
                    self.get_logger().info(f"Ball detected at position {cx}")
                else:
                    self.get_logger().info("No valid moments for contour")
                    self.redball_position = 320
            else:
                self.get_logger().info("Contour too small")
                self.redball_position = 320
            cv2.imwrite('/home/aisd/sample_camera_frame.jpg', cv_image)
            self.get_logger().info("Saved sample image to /home/aisd/sample_camera_frame.jpg")
        else:
            self.get_logger().info("No red pixels in mask")
            self.get_logger().info("no ball detected")
            self.redball_position = 320
        target_redball = self.br.cv2_to_imgmsg(cv_image, encoding='bgr8')
        self.image_publisher_.publish(target_redball)

    def stop_callback(self, msg):
        print("Received stop_status message")
        self.stop = msg.data

class CreateRedBallEnv(gym.Env):
    def __init__(self):
        print("Initializing CreateRedBallEnv")
        super().__init__()
        self.action_space = spaces.Discrete(641)
        self.observation_space = spaces.Box(low=0, high=640, shape=(2,), dtype=np.float32)
        rclpy.init()
        self.node = RedBall()
        self.current_position = 320
        self.previous_position = 320
        self.step_count = 0
        print("CreateRedBallEnv initialized")

    def reset(self, seed=None, options=None):
        print("Resetting environment")
        super().reset(seed=seed)
        self.current_position = 320
        self.previous_position = 320
        self.step_count = 0
        observation = np.array([self.current_position, self.previous_position], dtype=np.float32)
        info = {}
        return observation, info

    def step(self, action):
        print("Executing step")
        rclpy.spin_once(self.node, timeout_sec=0.1)
        print("Spin once completed")
        cmd_vel = Twist()
        cmd_vel.linear.x = 0.2
        cmd_vel.angular.z = (320.0 - float(action)) * 0.01
        self.node.publisher_.publish(cmd_vel)
        self.previous_position = self.current_position
        self.current_position = self.node.redball_position
        observation = np.array([self.current_position, self.previous_position], dtype=np.float32)
        reward = -0.01 * abs(320 - self.current_position)
        self.step_count += 1
        terminated = self.node.stop
        truncated = self.step_count >= 1000
        if self.node.redball_position == 320 and reward == -3.2:
            reward = -5.0
        info = {}
        return observation, reward, terminated, truncated, info

    def close(self):
        print("Closing environment")
        rclpy.shutdown()
