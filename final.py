#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped, PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
import math, numpy as np, time


class ObstacleAvoidingFollower(Node):
    def __init__(self):
        super().__init__('obstacle_avoiding_follower')

        # Publishers/Subscribers
        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.create_subscription(PoseStamped, '/goal_pose', self.goal_callback, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)

        # States
        self.current_pose = None
        self.goal_pose = None
        self.laser_data = None

        # Parameters
        self.safe_distance = 0.7
        self.stop_distance = 0.25
        self.linear_speed = 0.1
        self.max_ang_speed = 1.0
        self.goal_tolerance = 0.15

        self.state = "go_to_goal"
        self.following_side = None

        self.create_timer(0.1, self.control_loop)
        self.get_logger().info("Enhanced Path Follower with Obstacle Avoidance initialized!")

    # ---------- Callbacks ----------
    def odom_callback(self, msg):
        self.current_pose = msg.pose.pose

    def goal_callback(self, msg):
        self.goal_pose = msg.pose
        self.get_logger().info("Received new goal!")

    def scan_callback(self, msg):
        self.laser_data = np.array(msg.ranges)

    # ---------- Helpers ----------
    def get_yaw_from_quaternion(self, q):
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def normalize_angle(self, angle):
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle

    def change_state(self, new_state):
        if new_state != self.state:
            self.get_logger().info(f"STATE CHANGE: {self.state} → {new_state}")
            self.state = new_state

    # ---------- Main Loop ----------
    def control_loop(self):
        if self.current_pose is None or self.goal_pose is None or self.laser_data is None:
            return

        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = "base_link"

        num = len(self.laser_data)
        front_sector = np.nanmin(self.laser_data[num//2 - 20 : num//2 + 20])
        left_sector = np.nanmean(self.laser_data[num//2 + 60 : num//2 + 100])
        right_sector = np.nanmean(self.laser_data[num//2 - 100 : num//2 - 60])

        # 1️⃣ Emergency stop
        if front_sector < self.stop_distance:
            cmd.twist.linear.x = 0.0
            cmd.twist.angular.z = self.max_ang_speed * 0.8
            self.cmd_pub.publish(cmd)
            self.get_logger().warn("⚠️ EMERGENCY STOP: too close to obstacle!")
            return

        # 2️⃣ State logic
        if self.state == "go_to_goal":
            if front_sector < self.safe_distance:
                self.following_side = "left" if left_sector > right_sector else "right"
                self.change_state("avoid_obstacle")
            else:
                self.move_to_goal(cmd)
        elif self.state == "avoid_obstacle":
            if self.is_path_clear():
                self.change_state("go_to_goal")
            else:
                self.follow_obstacle(cmd, front_sector, left_sector, right_sector)

        self.cmd_pub.publish(cmd)

    # ---------- Behaviors ----------
    def move_to_goal(self, cmd):
        x = self.current_pose.position.x
        y = self.current_pose.position.y
        gx = self.goal_pose.position.x
        gy = self.goal_pose.position.y

        dx = gx - x
        dy = gy - y
        dist = math.sqrt(dx ** 2 + dy ** 2)
        yaw = self.get_yaw_from_quaternion(self.current_pose.orientation)
        goal_angle = math.atan2(dy, dx)
        angle_err = self.normalize_angle(goal_angle - yaw)

        if dist < self.goal_tolerance:
            self.get_logger().info("🎯 Goal reached!")
            cmd.twist.linear.x = 0.0
            cmd.twist.angular.z = 0.0
            self.change_state("stopped")
            return

        if abs(angle_err) > 0.3:
            cmd.twist.linear.x = 0.0
            cmd.twist.angular.z = 0.8 * angle_err
        else:
            cmd.twist.linear.x = self.linear_speed
            cmd.twist.angular.z = 0.5 * angle_err

    def follow_obstacle(self, cmd, front, left, right):
        """Maintain a safe offset and curve around the obstacle."""
        if self.following_side == "left":
            error = (left - self.safe_distance)
            cmd.twist.linear.x = 0.08
            cmd.twist.angular.z = -0.8 * error - 0.5 if front < self.safe_distance else -0.8 * error
        else:
            error = (right - self.safe_distance)
            cmd.twist.linear.x = 0.08
            cmd.twist.angular.z = 0.8 * error + 0.5 if front < self.safe_distance else 0.8 * error

    def is_path_clear(self):
        num = len(self.laser_data)
        forward = np.nanmin(self.laser_data[num//2 - 25 : num//2 + 25])
        return forward > self.safe_distance + 0.3


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleAvoidingFollower()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
