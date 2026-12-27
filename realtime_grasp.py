"""ArmPi Ultra 实时视觉抓取入口（容器 ArmPiUltra 内运行）。

主进程在 ROS_DOMAIN_ID=71 驱动控制链；每次观察以子进程切到默认相机域采集一帧。
运行前需已有控制域驱动和 kinematics 求解器（见文末命令）。--execute 才真正运动。
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from grasp_fsm import (
    ActionFeedback,
    Alignment,
    FSMSettings,
    GripperReading,
    GraspStateMachine,
    Observation,
    Target,
)
import realtime_vision as rv


SCRIPT = os.path.abspath(__file__)
HAND_TOOL_FROM_CAMERA_MM = np.array(
    [
        [-0.05562849, 0.11988812, 0.99122768, -105.59407],
        [-0.99121902, -0.12590764, -0.04039958, 7.34384],
        [0.11995971, -0.98477109, 0.12583943, 34.98082],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


class GraspCancelled(BaseException):
    """键盘控制器按下 H/S 时中止当前自动循环；不依赖硬件急停。"""


@dataclass(frozen=True)
class ApproachPlan:
    mode: str
    pitch_deg: float
    radial_m: float
    pre_target_m: tuple[float, float, float]
    grasp_target_m: tuple[float, float, float]
    approach_axis: tuple[float, float, float]
    travel_m: float

    def as_dict(self) -> dict[str, Any]:
        return {"approach_mode": self.mode, "pitch_deg": self.pitch_deg, "radial_m": round(self.radial_m, 4),
                "pre_target_m": [round(v, 4) for v in self.pre_target_m], "grasp_target_m": [round(v, 4) for v in self.grasp_target_m],
                "approach_axis": [round(v, 4) for v in self.approach_axis], "travel_m": self.travel_m}


def choose_approach_plan(top_center_base_m: tuple[float, float, float], *, top_max_radius_m: float = 0.22,
                         oblique_max_radius_m: float = 0.30, oblique_pitch_deg: float = 60.0,
                         low_pitch_deg: float = 30.0, top_pre_offset_m: float = 0.010,
                         oblique_standoff_m: float = 0.090, low_standoff_m: float = 0.110,
                         oblique_final_drop_m: float = 0.106, low_final_drop_m: float = 0.056) -> ApproachPlan:
    """按基座水平距离选择接近姿态；pitch90≈垂直向下，越小越倾斜。

    近处保留历史顶抓几何。斜抓/低角度抓取沿机器人指向目标的水平方向斜下接近，
    预抓取点从抓取点沿接近反方向后退，下降沿同一接近轴前进。
    """
    x, y, z = (float(v) for v in top_center_base_m)
    radial = math.hypot(x, y)
    dx, dy = (x / radial, y / radial) if radial > 1e-6 else (1.0, 0.0)
    if radial <= top_max_radius_m:
        return ApproachPlan("top", 85.0, radial, (x, y, z + top_pre_offset_m), (x, y, z), (0.0, 0.0, -1.0), 0.066)
    if radial <= oblique_max_radius_m:
        mode, pitch, standoff, depth = "oblique", oblique_pitch_deg, oblique_standoff_m, oblique_final_drop_m
    else:
        mode, pitch, standoff, depth = "low_angle", low_pitch_deg, low_standoff_m, low_final_drop_m
    a = math.radians(pitch)
    axis = (math.cos(a) * dx, math.cos(a) * dy, -math.sin(a))
    grasp = (x, y, z - depth)
    pre = tuple(g - axis[i] * standoff for i, g in enumerate(grasp))
    return ApproachPlan(mode, pitch, radial, pre, grasp, axis, standoff)


def wrist_delta_pulses(block_yaw_rad: float, current_roll: float,
                       baseline_roll: float = 503.0, baseline_jaw_deg: float = 1.35,
                       degree_per_pulse: float = 0.24) -> tuple[int, float, float, float]:
    """返回 (脉冲增量, 块边角°, 当前爪口角°, 归一化到±45°的角度误差°)。

    实测成功帧 open200 时爪尖连线在图像中约+1.35°（图像x向右、y向下为正）；
    正向腕滚脉冲使爪口在画面中顺时针增加约0.24°/脉冲。方块每90°等价，取最近对边。
    """
    block_deg = math.degrees(block_yaw_rad)
    jaw_deg = baseline_jaw_deg + (current_roll - baseline_roll) * degree_per_pulse
    error_deg = (block_deg - jaw_deg + 45.0) % 90.0 - 45.0
    delta = int(round(error_deg / degree_per_pulse))
    return delta, block_deg, jaw_deg, error_deg


def camera_once() -> int:
    """子进程：默认域采集一帧 RGB，stdout 只输出一行 JSON。"""
    os.environ.pop("ROS_DOMAIN_ID", None)
    os.environ.pop("ROS_LOCALHOST_ONLY", None)
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image

    rclpy.init()
    node = rclpy.create_node("realtime_grasp_camera_worker", enable_rosout=False)
    frames: list[tuple[int, np.ndarray, str]] = []
    info: dict[str, Any] = {}
    distortion: list[float] = []

    def on_rgb(msg: Image) -> None:
        if msg.encoding != "bgr8" or len(frames) >= 8:
            return
        im = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
        im = im[:, : msg.width * 3].reshape(msg.height, msg.width, 3).copy()
        stamp = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        frames.append((stamp, im, str(msg.header.frame_id)))

    def on_info(msg: CameraInfo) -> None:
        nonlocal distortion
        info.update({"k": [float(v) for v in msg.k], "width": int(msg.width), "height": int(msg.height)})
        distortion = [float(v) for v in msg.d]

    node.create_subscription(Image, "/depth_cam/rgb/image_raw", on_rgb, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, "/depth_cam/rgb/camera_info", on_info, qos_profile_sensor_data)
    end = time.monotonic() + 10.0
    # 实时对准每步只需要最新稳定帧；等待6帧会增加数百毫秒延迟。
    while time.monotonic() < end and len(frames) < 2:
        rclpy.spin_once(node, timeout_sec=0.15)
    node.destroy_node()
    rclpy.shutdown()
    if len(frames) < 2 or not info:
        print(json.dumps({"ok": False, "error": "camera_frames_or_info_missing", "frames": len(frames)}))
        return 2
    stamp, image, frame_id = frames[-1]
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        print(json.dumps({"ok": False, "error": "jpeg_encode_failed"}))
        return 2
    print(
        json.dumps(
            {
                "ok": True,
                "stamp_ns": stamp,
                "frame_id": frame_id,
                "rgb_jpeg_b64": base64.b64encode(encoded.tobytes()).decode("ascii"),
                **info,
                "d": distortion,
            }
        )
    )
    return 0


def camera_stream(max_fps: float = 12.0) -> int:
    """默认域持续预览进程：stdout 每帧输出一行 JSON，仅用于监控界面，不驱动舵机。"""
    os.environ.pop("ROS_DOMAIN_ID", None)
    os.environ.pop("ROS_LOCALHOST_ONLY", None)
    os.environ["PYTHONUNBUFFERED"] = "1"
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    rclpy.init()
    node = rclpy.create_node("grasp_dashboard_camera_stream", enable_rosout=False)
    latest: dict[str, Any] = {"image": None, "stamp": -1}
    info: dict[str, Any] = {}

    def on_rgb(msg: Image) -> None:
        if msg.encoding != "bgr8":
            return
        im = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
        latest["image"] = im[:, : msg.width * 3].reshape(msg.height, msg.width, 3).copy()
        latest["stamp"] = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)

    def on_info(msg: CameraInfo) -> None:
        info.update({"k": [float(v) for v in msg.k], "d": [float(v) for v in msg.d], "width": int(msg.width), "height": int(msg.height)})

    node.create_subscription(Image, "/depth_cam/rgb/image_raw", on_rgb, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, "/depth_cam/rgb/camera_info", on_info, qos_profile_sensor_data)
    period = 1.0 / max(1.0, max_fps)
    next_emit = 0.0
    last_stamp = -1
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.025)
            now = time.monotonic()
            if latest["image"] is None or not info or latest["stamp"] == last_stamp or now < next_emit:
                continue
            ok, encoded = cv2.imencode(".jpg", latest["image"], [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                continue
            last_stamp = latest["stamp"]
            next_emit = now + period
            print(json.dumps({"ok": True, "stamp_ns": last_stamp, "rgb_jpeg_b64": base64.b64encode(encoded.tobytes()).decode("ascii"), **info}), flush=True)
    except (BrokenPipeError, KeyboardInterrupt):
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


class LiveGraspDriver:
    def __init__(self, settings: FSMSettings, center_gain_pulses_per_px: float = 0.30,
                 descent_drop_m: float = 0.066, lift_rise_m: float = 0.011,
                 max_base_step_pulses: int = 24, alignment_sample_period_s: float = 0.1,
                 max_vertical_step_mm: float = 3.0, min_base_step_pulses: int = 5,
                 cancel_event: threading.Event | None = None):
        os.environ.setdefault("ROS_DOMAIN_ID", "71")
        os.environ.setdefault("ROS_LOCALHOST_ONLY", "1")
        import rclpy
        from kinematics_msgs.srv import SetJointValue, SetRobotPose
        from ros_robot_controller_msgs.msg import GetBusServoCmd
        from ros_robot_controller_msgs.srv import GetBusServoState
        from servo_controller_msgs.msg import ServoPosition, ServosPosition

        self._rclpy = rclpy
        self._GetBusServoCmd = GetBusServoCmd
        self._GetBusServoState = GetBusServoState
        self._ServoPosition = ServoPosition
        self._ServosPosition = ServosPosition
        self._SetJointValue = SetJointValue
        self._SetRobotPose = SetRobotPose
        self.settings = settings
        self.center_gain = center_gain_pulses_per_px
        self.descent_drop_m = descent_drop_m
        self.lift_rise_m = lift_rise_m
        self.max_base_step_pulses = int(max_base_step_pulses)
        self.alignment_sample_period_s = float(alignment_sample_period_s)
        self.max_vertical_step_mm = float(max_vertical_step_mm)
        self.min_base_step_pulses = int(min_base_step_pulses)
        self._last_alignment_sample_s: float | None = None
        self.cancel_event = cancel_event
        rclpy.init()
        self.node = rclpy.create_node("realtime_grasp_control", enable_rosout=False)
        self.state = self.node.create_client(GetBusServoState, "/ros_robot_controller/bus_servo/get_state")
        self.fk_client = self.node.create_client(SetJointValue, "/kinematics/set_joint_value_target")
        self.ik_client = self.node.create_client(SetRobotPose, "/kinematics/set_pose_target")
        for client in (self.state, self.fk_client, self.ik_client):
            if not client.wait_for_service(timeout_sec=8.0):
                raise RuntimeError(f"required service unavailable: {client.srv_name}")
        self.pub = self.node.create_publisher(ServosPosition, "/servo_controller", 1)
        deadline = time.monotonic() + 5.0
        while self.node.count_subscribers("/servo_controller") < 1 and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        if self.node.count_subscribers("/servo_controller") < 1:
            raise RuntimeError("no /servo_controller subscriber")
        self._last_bbox: tuple[float, float, float, float] | None = None
        self._stable_count = 0
        self._latest_estimate: rv.CubeEstimate | None = None
        self._latest_camera: dict[str, Any] | None = None
        self._pre_pose_m: np.ndarray | None = None
        self._pre_pulses: dict[int, int] | None = None
        self._last_read_all: dict[int, dict[str, Any]] = {}
        self._approach_plan: ApproachPlan | None = None
        self.live_frame_source = None
        self._source_frame_sequence = 0
        self.top_max_radius_m = 0.22
        self.oblique_max_radius_m = 0.30
        self.oblique_pitch_deg = 60.0
        self.low_pitch_deg = 30.0
        self.non_top_vertical_extra_m = 0.100

    def _spin(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self._check_cancel()
            self._rclpy.spin_once(self.node, timeout_sec=0.08)

    def _check_cancel(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise GraspCancelled()

    def _call(self, client, request, timeout: float = 8.0):
        future = client.call_async(request)
        self._rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout)
        if not future.done():
            raise TimeoutError(f"service timeout: {client.srv_name}")
        return future.result()

    def read_servos(self) -> dict[int, dict[str, Any]]:
        result: dict[int, dict[str, Any]] = {}
        for sid in range(1, 7):
            # 只读位置。原厂驱动的温度解析曾触发 struct.error 并让底层节点退出；
            # 实时抓取闭环只需要位置来确定夹爪是否被蓝块挡住。
            cmd = self._GetBusServoCmd(id=sid, get_position=1)
            try:
                response = self._call(self.state, self._GetBusServoState.Request(cmd=[cmd]), 2.5)
            except Exception:
                response = None
            if response is not None and response.success and len(response.state) == 1 and len(response.state[0].position) == 1:
                state = response.state[0]
                result[sid] = {
                    "position": int(round(float(state.position[0]))),
                    "temperature": None,
                }
            else:
                result[sid] = {"position": None, "temperature": None}
        self._last_read_all = result
        return result

    @staticmethod
    def _arm_vector(readings: dict[int, dict[str, Any]]) -> list[float] | None:
        order = [6, 5, 4, 3, 2]  # kinematics pulse2angle order
        values = [readings[i]["position"] for i in order]
        return None if any(v is None for v in values) else [float(v) for v in values]

    def _fk(self, readings: dict[int, dict[str, Any]] | None = None) -> tuple[np.ndarray, np.ndarray]:
        vector = self._arm_vector(readings or self.read_servos())
        if vector is None:
            raise RuntimeError("incomplete arm feedback")
        req = self._SetJointValue.Request()
        req.joint_value = vector
        response = self._call(self.fk_client, req)
        if not response.success or not response.solution:
            raise RuntimeError("FK returned no solution")
        p = response.pose.position
        q = response.pose.orientation
        # 四元数 xyzw -> rotation matrix (no scipy dependency in runtime).
        x, y, z, w = q.x, q.y, q.z, q.w
        rotation = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        return np.array([p.x, p.y, p.z], dtype=float) * 1000.0, rotation

    def _ik(self, position_m: list[float], pitch: float = 85.0) -> list[float]:
        req = self._SetRobotPose.Request()
        req.position = [float(v) for v in position_m]
        req.pitch = float(pitch)
        req.pitch_range = [-90.0, 90.0]
        req.resolution = 1.0
        req.duration = 1.0
        response = self._call(self.ik_client, req, 9.0)
        pulses = [float(v) for v in response.pulse]
        if not response.success or len(pulses) != 5:
            raise RuntimeError(f"IK returned invalid pulse target: {pulses}")
        return pulses

    def _publish(self, targets: dict[int, float], duration: float, settle: float | None = None) -> None:
        self._check_cancel()
        msg = self._ServosPosition()
        msg.duration = float(duration)
        msg.position_unit = "pulse"
        msg.position = [self._ServoPosition(id=i, position=float(p)) for i, p in sorted(targets.items())]
        self.pub.publish(msg)
        self._spin((duration if settle is None else settle) + 0.6)

    def _publish_smooth(self, targets: dict[int, float], total_duration: float, start_readings: dict[int, dict[str, Any]]) -> None:
        """自由空间小步对准的四段S曲线：两端速度趋零，中段平滑通过。"""
        start: dict[int, float] = {}
        for sid in targets:
            value = start_readings.get(sid, {}).get("position")
            if value is None:
                self._publish(targets, total_duration)
                return
            start[sid] = float(value)
        total = max(0.20, float(total_duration))
        segment = total / 4.0
        # smoothstep s=3t²-2t³ 在四个等分时刻的位置比例。
        for index, fraction in enumerate((0.15625, 0.5, 0.84375, 1.0)):
            self._check_cancel()
            waypoint = {sid: start[sid] + (end - start[sid]) * fraction for sid, end in targets.items()}
            msg = self._ServosPosition()
            msg.duration = float(segment)
            msg.position_unit = "pulse"
            msg.position = [self._ServoPosition(id=i, position=float(p)) for i, p in sorted(waypoint.items())]
            self.pub.publish(msg)
            self._spin(segment + (0.10 if index == 3 else 0.018))

    def _capture(self) -> np.ndarray:
        self._check_cancel()
        if self.live_frame_source is not None:
            try:
                frame, payload, sequence = self.live_frame_source(self._source_frame_sequence, 4.0)
                self._source_frame_sequence = sequence
                self._latest_camera = payload
                return frame.copy()
            except TimeoutError:
                # 预览流短暂中断时回退到独立取帧；监控故障不阻断抓取。
                pass
        env = os.environ.copy()
        env.pop("ROS_DOMAIN_ID", None)
        env.pop("ROS_LOCALHOST_ONLY", None)
        env["PYTHONUNBUFFERED"] = "1"
        completed = subprocess.run(
            [sys.executable, "-B", SCRIPT, "--camera-once"],
            env=env, capture_output=True, text=True, timeout=16, check=False,
        )
        self._check_cancel()
        lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        if completed.returncode != 0 or not lines:
            raise RuntimeError(f"camera worker failed rc={completed.returncode} stderr={completed.stderr[-300:]}")
        payload = json.loads(lines[-1])
        if not payload.get("ok"):
            raise RuntimeError(f"camera worker error: {payload.get('error')}")
        raw = base64.b64decode(payload["rgb_jpeg_b64"])
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("camera JPEG decode failed")
        self._latest_camera = payload
        return frame

    def observe(self) -> Observation:
        try:
            frame = self._capture()
            try:
                cv2.imwrite("/tmp/grasp-observe-last.jpg", frame)
            except Exception:
                pass
            cam = self._latest_camera
            k = np.asarray(cam["k"], float).reshape(3, 3)
            distortion = np.asarray(cam.get("d", []), float)
            estimate = rv.detect_cube_pose(frame, k, distortion if distortion.size else None)
            self._latest_estimate = estimate
            if estimate.valid and estimate.bbox_xywh is not None:
                x, y, w, h = estimate.bbox_xywh
                bbox = (float(x), float(y), float(w), float(h))
                if self._last_bbox is not None and max(abs(a - b) for a, b in zip(bbox, self._last_bbox)) <= 12.0:
                    self._stable_count += 1
                else:
                    self._stable_count = 1
                self._last_bbox = bbox
            else:
                self._stable_count = 0
                self._last_bbox = None
            return Observation(self._stable_count >= 2, estimate.valid, frame, time.time(), {"estimate": estimate.to_dict()})
        except Exception as exc:
            return Observation(False, False, None, time.time(), {"error": repr(exc)})

    def _scan_frame_has_target(self) -> bool:
        # 扫视时单帧反光/边缘几何可能偶然有效；停扫前在原地确认至少两张相近的有效帧。
        previous_bbox: tuple[float, float, float, float] | None = None
        for _ in range(3):
            frame = self._capture()
            cam = self._latest_camera
            assert cam is not None
            k = np.asarray(cam["k"], float).reshape(3, 3)
            distortion = np.asarray(cam.get("d", []), float)
            estimate = rv.detect_cube_pose(frame, k, distortion if distortion.size else None)
            if not estimate.valid or estimate.bbox_xywh is None:
                previous_bbox = None
                continue
            bbox = tuple(float(v) for v in estimate.bbox_xywh)
            if previous_bbox is not None and max(abs(a - b) for a, b in zip(bbox, previous_bbox)) <= 12.0:
                self._latest_estimate = estimate
                self._last_bbox = None
                self._stable_count = 0
                return True
            previous_bbox = bbox
        return False

    def search_for_target(self) -> ActionFeedback:
        """看不到蓝块时的扫视：ID6底座小步扫过前半球，同时ID3腕俯仰缓慢向上抬起。"""
        steps: list[dict[str, Any]] = []
        try:
            self._check_cancel()
            readings = self.read_servos()
            base_now, wrist_now = readings[6]["position"], readings[3]["position"]
            if base_now is None or wrist_now is None:
                return ActionFeedback(False, "scan_feedback_missing")
            upper, lower, wrist_up = 920, 90, 45
            base, wrist = int(base_now), max(wrist_up, int(wrist_now))
            # 第一段：向正方向扫到边界，ID3每次减5脉冲（约1.2°）缓慢抬腕。
            while base < upper:
                base_next = min(upper, base + 45)
                wrist_next = max(wrist_up, wrist - 5)
                tg = {6: float(base_next), 3: float(wrist_next)}
                self._publish(tg, 0.35, settle=0.65)
                after = self.read_servos()
                base = int(after[6]["position"]) if after[6]["position"] is not None else base_next
                wrist = int(after[3]["position"]) if after[3]["position"] is not None else wrist_next
                steps.append({"direction": "positive", **tg, "actual_base": base, "actual_id3": wrist})
                if self._scan_frame_has_target():
                    return ActionFeedback(True, "target_found_during_scan_positive", {"steps": steps, "found_at": steps[-1]})
            # 第二段：反向扫过整段观察范围，腕部继续抬到上限附近。
            while base > lower:
                base_next = max(lower, base - 45)
                wrist_next = max(wrist_up, wrist - 5)
                tg = {6: float(base_next), 3: float(wrist_next)}
                self._publish(tg, 0.35, settle=0.65)
                after = self.read_servos()
                base = int(after[6]["position"]) if after[6]["position"] is not None else base_next
                wrist = int(after[3]["position"]) if after[3]["position"] is not None else wrist_next
                steps.append({"direction": "negative", **tg, "actual_base": base, "actual_id3": wrist})
                if self._scan_frame_has_target():
                    return ActionFeedback(True, "target_found_during_scan_negative", {"steps": steps, "found_at": steps[-1]})
            # 全程没找到：回观察位，明确报告失败。
            home = {1: 200.0, 2: 500.0, 3: 114.0, 4: 827.0, 5: 601.0, 6: 513.0}
            self._publish(home, 1.5)
            return ActionFeedback(False, "no_blue_target_during_full_scan", {"steps": steps, "scanned": len(steps)})
        except GraspCancelled:
            raise
        except Exception as exc:
            return ActionFeedback(False, repr(exc), {"steps": steps})

    def locate(self, observation: Observation) -> Target:
        estimate = self._latest_estimate
        if estimate is None or not estimate.valid or estimate.top_center_mm is None or estimate.quad_px is None:
            return Target(False)
        try:
            p_tool_mm, rot_tool = self._fk()
            p_cam = np.r_[np.asarray(estimate.top_center_mm), 1.0]
            p_tool_from_cam = HAND_TOOL_FROM_CAMERA_MM @ p_cam
            p_base_mm = p_tool_mm + rot_tool @ p_tool_from_cam[:3]
            quad = np.asarray(estimate.quad_px)
            return Target(
                True, tuple(float(v) for v in quad.mean(axis=0)),
                tuple(float(v) / 1000.0 for v in p_base_mm),
                math.atan2(estimate.rotation[1][0], estimate.rotation[0][0]),
                estimate.reprojection_rms_px,
                {"p_cam_mm": estimate.top_center_mm, "bbox": estimate.bbox_xywh},
            )
        except Exception:
            return Target(False)

    def return_to_observe(self) -> ActionFeedback:
        targets = {1: 200.0, 2: 500.0, 3: 114.0, 4: 827.0, 5: 601.0, 6: 513.0}
        try:
            self._approach_plan = None
            self._publish(targets, 1.5)
            readings = self.read_servos()
            recenter_steps: list[dict[str, Any]] = []
            for _ in range(3):
                frame = self._capture()
                cam = self._latest_camera
                k = np.asarray(cam["k"], float).reshape(3, 3)
                dist = np.asarray(cam.get("d", []), float)
                estimate = rv.detect_cube_pose(frame, k, dist if dist.size else None)
                if estimate.bbox_xywh is None:
                    break
                bx, by, bw, bh = estimate.bbox_xywh
                cube_x = bx + (bw - 1) / 2.0
                error_to_center = frame.shape[1] / 2.0 - cube_x
                recenter_steps.append({"cube_x": cube_x, "error_to_center_px": error_to_center, "estimate_valid": estimate.valid, "reason": estimate.reason})
                if abs(error_to_center) <= 55.0:
                    break
                # 正脉冲使画面中的固定目标向右移动；每脉冲约0.24°、约1.7px。
                delta = int(round(error_to_center * self.center_gain))
                delta = max(-160, min(160, delta))
                current = self.read_servos()[6]["position"]
                if current is None or delta == 0:
                    break
                duration = max(0.3, min(1.6, abs(delta) * 0.0125))
                self._publish({6: float(current + delta)}, duration)
                recenter_steps[-1]["delta_pulses"] = delta
                recenter_steps[-1]["new_base_target"] = current + delta
            self._last_bbox = None
            self._stable_count = 0
            readback_ok = all(readings[i]["position"] is not None for i in range(1, 7))
            centered_ok = len(recenter_steps) > 0
            return ActionFeedback(
                readback_ok,
                "home_and_center_target_observation" if centered_ok else "home_observation_pose_target_not_visible",
                {"targets": targets, "actual": readings, "recenter_steps": recenter_steps,
                 "readback_ok": readback_ok, "target_visible": centered_ok},
            )
        except Exception as exc:
            return ActionFeedback(False, repr(exc))

    def open_gripper(self) -> ActionFeedback:
        try:
            self._publish({1: float(self.settings.gripper_open)}, 0.6)
            reading = self.read_gripper()
            ok = reading.position is not None and abs(reading.position - self.settings.gripper_open) <= 20
            return ActionFeedback(ok, "gripper_open", {"position": reading.position})
        except Exception as exc:
            return ActionFeedback(False, repr(exc))

    @staticmethod
    def _plan_with_pitch(plan: ApproachPlan, pitch: float) -> ApproachPlan:
        a = math.radians(pitch)
        axis = (plan.approach_axis[0] * math.cos(a) / max(1e-9, math.cos(math.radians(plan.pitch_deg))),
                plan.approach_axis[1] * math.cos(a) / max(1e-9, math.cos(math.radians(plan.pitch_deg))), -math.sin(a))
        pre = tuple(g - axis[i] * plan.travel_m for i, g in enumerate(plan.grasp_target_m))
        return ApproachPlan(plan.mode, float(pitch), plan.radial_m, pre, plan.grasp_target_m, axis, plan.travel_m)

    def _feasibility(self, plan: ApproachPlan) -> tuple[dict[str, Any] | None, list[float]]:
        """抓取前只做IK预检，不发任何舵机目标；返回评分与预抓取脉冲。"""
        pre = np.asarray(plan.pre_target_m, float)
        if plan.mode == "top":
            final = pre + np.array([0.0, 0.0, -self.descent_drop_m])
            points = [pre, final]
        else:
            axis = np.asarray(plan.approach_axis, float)
            diagonal = pre + axis * plan.travel_m
            final = diagonal + np.array([0.0, 0.0, -self.non_top_vertical_extra_m])
            points = [pre, pre + axis * plan.travel_m * 0.5, diagonal, final]
        solutions: list[list[float]] = []
        try:
            for point in points:
                pulses = self._ik(point.tolist(), plan.pitch_deg)
                if len(pulses) != 5 or any(not (60.0 <= float(p) <= 940.0) for p in pulses):
                    return None, []
                solutions.append(pulses)
        except Exception:
            return None, []
        margins = [min(float(p) - 60.0, 940.0 - float(p)) for pulses in solutions for p in pulses]
        return {"soft_limit_margin_pulses": round(min(margins), 1), "checked_points": len(points), "pre_pulses": [round(float(p), 1) for p in solutions[0]]}, solutions[0]

    def plan_and_check_grasp(self, target: Target) -> tuple[ApproachPlan | None, list[float], dict[str, Any]]:
        """距离给出首选姿态；若IK或软限位不通过，依次尝试更倾斜的姿态。"""
        if target.top_center_base_m is None:
            return None, [], {"reason": "target_missing"}
        base = choose_approach_plan(target.top_center_base_m, top_max_radius_m=self.top_max_radius_m,
                                    oblique_max_radius_m=self.oblique_max_radius_m,
                                    oblique_pitch_deg=self.oblique_pitch_deg, low_pitch_deg=self.low_pitch_deg)
        candidates: list[ApproachPlan] = [base]
        if base.mode == "top":
            forced = choose_approach_plan(target.top_center_base_m, top_max_radius_m=-1.0, oblique_max_radius_m=10.0, oblique_pitch_deg=60.0)
            candidates += [self._plan_with_pitch(forced, p) for p in (60.0, 50.0, 40.0, 30.0)]
        elif base.pitch_deg > 30.0:
            candidates += [self._plan_with_pitch(base, p) for p in (60.0, 50.0, 40.0, 30.0) if p < base.pitch_deg]
        attempts: list[dict[str, Any]] = []
        for candidate in candidates:
            score, pulses = self._feasibility(candidate)
            attempts.append({"pitch_deg": candidate.pitch_deg, "feasible": score is not None, "score": score})
            if score is not None:
                return candidate, pulses, {"selected": candidate.as_dict(), "candidates_checked": len(attempts), "ik_precheck": score, "attempts": attempts}
        return None, [], {"reason": "no_feasible_grasp_candidate", "attempts": attempts}

    def move_pregrasp(self, target: Target) -> ActionFeedback:
        if target.top_center_base_m is None:
            return ActionFeedback(False, "target_missing")
        try:
            self._approach_plan = None
            plan, pulses, planning_meta = self.plan_and_check_grasp(target)
            if plan is None:
                return ActionFeedback(False, str(planning_meta.get("reason", "no_feasible_grasp_plan")), planning_meta)
            self._approach_plan = plan
            targets = {6: pulses[0], 5: pulses[1], 4: pulses[2], 3: pulses[3], 2: pulses[4], 1: float(self.settings.gripper_open)}
            self._publish(targets, 1.5)
            readings = self.read_servos()
            arm = self._arm_vector(readings)
            if arm is None:
                return ActionFeedback(False, "incomplete_feedback_after_pregrasp")
            self._pre_pulses = {i: readings[i]["position"] for i in (6, 5, 4, 3, 2) if readings[i]["position"] is not None}
            self._pre_pose_m, _ = self._fk(readings)
            errors = [abs(a - b) for a, b in zip(arm, pulses[:4] + pulses[4:])]
            tracking_ok = max(errors) <= 30.0
            return ActionFeedback(tracking_ok, "pregrasp_executed", {"targets": targets, "actual": readings, "pose_mm": self._pre_pose_m.tolist(), **plan.as_dict(), **planning_meta})
        except Exception as exc:
            return ActionFeedback(False, repr(exc))

    def measure_alignment(self) -> Alignment:
        try:
            if self._last_alignment_sample_s is not None:
                wait = self._last_alignment_sample_s + self.alignment_sample_period_s - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            frame = self._capture()
            # 非顶抓姿态的相机投影会随俯仰变化，原来的固定像素设定点不适用。
            # 第一版斜抓分支使用世界坐标规划直接接近；顶抓仍使用完整二维视觉微调。
            if self._approach_plan is not None and self._approach_plan.mode != "top":
                stamp = time.monotonic()
                self._last_alignment_sample_s = stamp
                return Alignment(True, 0.0, stamp, {"valid": True, "error_x_px": 0.0, "error_y_px": 0.0, "approach_mode": self._approach_plan.mode, "aligned_by": "world_coordinate_plan", "pixels_per_mm": 3.4})
            result = rv.measure_centering(frame)
            try:
                cv2.imwrite("/tmp/grasp-align-last.jpg", frame)
            except Exception:
                pass
            stamp = time.monotonic()
            self._last_alignment_sample_s = stamp
            if not result.get("valid"):
                return Alignment(False, 1e9, stamp, result)
            # 固定像素/毫米回退值来自成功预抓取的工作距离；小步闭环中只用于限幅换算。
            result.setdefault("pixels_per_mm", 3.4)
            return Alignment(True, abs(float(result["error_x_px"])), stamp, result)
        except Exception as exc:
            return Alignment(False, 1e9, None, {"error": repr(exc)})

    def nudge_center(self, alignment: Alignment) -> ActionFeedback:
        try:
            readings = self.read_servos()
            error_x = float(alignment.meta.get("error_x_px", alignment.meta.get("error_px", 0.0)))
            error_y = float(alignment.meta.get("error_y_px", 0.0))
            need_x = abs(error_x) > self.settings.center_tolerance_px
            need_y = abs(error_y) > self.settings.center_tolerance_y_px
            # 两轴同时超差时先修相对更严重的轴，避免较小的一轴卡死导致另一轴永不修正。
            choose_x = need_x and (not need_y or abs(error_x) / self.settings.center_tolerance_px >= abs(error_y) / self.settings.center_tolerance_y_px)
            if choose_x:
                current = readings[6]["position"]
                if current is None:
                    return ActionFeedback(False, "id6_feedback_missing")
                # 分段自适应：大误差快速拉回，中误差中步，近目标才用小步避免过冲。
                abs_error = abs(error_x)
                if abs_error > 160.0:
                    step_limit = max(self.max_base_step_pulses, 72)
                elif abs_error > 80.0:
                    step_limit = max(self.max_base_step_pulses, 48)
                else:
                    step_limit = self.max_base_step_pulses
                delta = max(-step_limit, min(step_limit, int(round(-error_x * self.center_gain))))
                if delta == 0:
                    return ActionFeedback(False, "zero_base_correction")
                # 3脉冲在此底座上可能只落在传动死区，视觉几乎不变；非零修正至少给有效小步。
                if abs(delta) < self.min_base_step_pulses:
                    delta = self.min_base_step_pulses if delta > 0 else -self.min_base_step_pulses
                # 底座机械范围约49..951；留余量，防止大步修正把目标送出限位。
                target = max(65, min(935, current + delta))
                delta = target - current
                if delta == 0:
                    return ActionFeedback(False, "base_at_safe_limit_error_x=" + str(error_x))
                duration = max(0.12, min(0.45, abs(delta) * 0.008))
                self._publish_smooth({6: float(target)}, max(0.16, min(0.45, abs(delta) * 0.009)), readings)
                after = self.read_servos()
                self._pre_pose_m, _ = self._fk(after)
                ok = after[6]["position"] is not None and abs(after[6]["position"] - target) <= 12
                return ActionFeedback(ok, "base_visual_servo_step", {"error_x_px": error_x, "error_y_px": error_y, "delta_pulses": delta, "id6_target": target, "id6_actual": after[6]["position"], "smooth_segments": 4, "updated_pre_pose_mm": self._pre_pose_m.tolist()})
            if need_y:
                px_per_mm = max(1.0, float(alignment.meta.get("pixels_per_mm", 3.4)))
                step_mm = max(-self.max_vertical_step_mm, min(self.max_vertical_step_mm, error_y / px_per_mm))
                p_mm, rot_tool = self._fk(readings)
                # H 的列是相机轴在工具系中的方向；转到底座系后取图像向下轴做前后微移。
                down_axis_base = rot_tool @ HAND_TOOL_FROM_CAMERA_MM[:3, 1]
                target_base_m = (p_mm + down_axis_base * step_mm) / 1000.0
                pulses = self._ik(target_base_m.tolist(), 85.0)
                # 上下/前后微调只动肩、肘、腕；底座和腕部偏航保持锁定，避免与横向底座
                # 修正互相打架而出现左右晃动。
                tg = {5: pulses[1], 4: pulses[2], 3: pulses[3]}
                self._publish_smooth(tg, max(0.16, min(0.38, abs(step_mm) * 0.08 + 0.10)), readings)
                after = self.read_servos()
                self._pre_pose_m, _ = self._fk(after)
                ok = all(after[i]["position"] is not None for i in range(2, 7))
                return ActionFeedback(ok, "xy_visual_servo_step", {"error_x_px": error_x, "error_y_px": error_y, "step_mm": step_mm, "targets": tg, "smooth_segments": 4, "updated_pre_pose_mm": self._pre_pose_m.tolist()})
            return ActionFeedback(False, "alignment_errors_inside_tolerance_no_correction")
        except Exception as exc:
            return ActionFeedback(False, repr(exc))

    def align_wrist(self, target: Target) -> ActionFeedback:
        """到位居中后只转腕滚ID2，使张开的夹爪与蓝块一组对边平行。"""
        try:
            self._check_cancel()
            if self._approach_plan is not None and self._approach_plan.mode != "top":
                return ActionFeedback(True, "wrist_roll_left_at_ik_plan_for_non_top", {"approach_mode": self._approach_plan.mode, "note": "top_down_wrist_calibration_not_applied"})
            if target.yaw_rad is None:
                return ActionFeedback(False, "target_yaw_missing")
            readings = self.read_servos()
            current_roll = readings[2]["position"]
            if current_roll is None:
                return ActionFeedback(False, "wrist_roll_feedback_missing")
            delta, block_deg, jaw_deg, error_deg = wrist_delta_pulses(target.yaw_rad, float(current_roll))
            # 腕滚限位99..889；留出余量并限制单次最大约45°。
            delta = max(-180, min(180, delta))
            target_roll = max(110, min(880, int(current_roll) + delta))
            actual_delta = target_roll - int(current_roll)
            if actual_delta == 0:
                return ActionFeedback(True, "wrist_already_parallel", {"block_deg": block_deg, "jaw_deg": jaw_deg, "error_deg": error_deg, "delta_pulses": 0, "id2_actual": current_roll})
            duration = max(0.18, min(0.38, abs(actual_delta) * 0.0025 + 0.10))
            self._publish_smooth({2: float(target_roll)}, duration, readings)
            after = self.read_servos()
            self._pre_pose_m, _ = self._fk(after)
            actual = after[2]["position"]
            return ActionFeedback(
                actual is not None,
                "wrist_rotated_parallel_to_cube_edges",
                {"block_deg": block_deg, "jaw_deg_before": jaw_deg, "error_deg": error_deg,
                 "delta_pulses": actual_delta, "id2_target": target_roll, "id2_actual": actual,
                 "updated_pre_pose_mm": self._pre_pose_m.tolist()},
            )
        except GraspCancelled:
            raise
        except Exception as exc:
            return ActionFeedback(False, repr(exc))

    def descend(self, target: Target) -> ActionFeedback:
        try:
            if self._pre_pose_m is None:
                return ActionFeedback(False, "pregrasp_pose_missing")
            p = self._pre_pose_m.copy()
            plan = self._approach_plan
            if plan is not None and plan.mode != "top":
                p = p + np.asarray(plan.approach_axis, dtype=float) * plan.travel_m * 1000.0
                pitch = plan.pitch_deg
            else:
                p[2] -= self.descent_drop_m * 1000.0
                pitch = 85.0
            pulses = self._ik((p / 1000.0).tolist(), pitch)
            tg = {5: pulses[1], 4: pulses[2], 3: pulses[3]}
            self._publish(tg, 1.0)
            if plan is not None and plan.mode != "top" and self.non_top_vertical_extra_m > 0.0:
                # 斜向定位完成后只做竖直下探，不再增加水平前伸，修正斜抓末端仍偏高的问题。
                mid = self.read_servos()
                if any(mid[i]["position"] is None for i in (2, 3, 4, 5, 6)):
                    return ActionFeedback(False, "feedback_missing_before_vertical_extra")
                p_mid, _ = self._fk(mid)
                p = p_mid.copy()
                p[2] -= self.non_top_vertical_extra_m * 1000.0
                pulses2 = self._ik((p / 1000.0).tolist(), pitch)
                tg2 = {5: pulses2[1], 4: pulses2[2], 3: pulses2[3]}
                self._publish(tg2, 0.65)
                tg.update({f"extra_{k}": v for k, v in tg2.items()})
            after = self.read_servos()
            ok = all(after[i]["position"] is not None for i in (2, 3, 4, 5, 6))
            return ActionFeedback(ok, "descended", {"targets": tg, "actual": after, "approach_mode": plan.mode if plan else "top", "vertical_extra_m": self.non_top_vertical_extra_m if plan is not None and plan.mode != "top" else 0.0, "target_m": [round(float(v), 4) for v in p / 1000.0]})
        except Exception as exc:
            return ActionFeedback(False, repr(exc))

    def close_gripper(self) -> ActionFeedback:
        try:
            self._publish({1: float(self.settings.gripper_close)}, 0.5)
            return ActionFeedback(True, "close_published")
        except Exception as exc:
            return ActionFeedback(False, repr(exc))

    def read_gripper(self) -> GripperReading:
        for _ in range(4):
            readings = self.read_servos()
            pos = readings[1]["position"]
            if pos is not None:
                return GripperReading(int(pos), readings[1]["temperature"], {"all": readings})
            self._spin(0.15)
        return GripperReading(None)

    def lift(self, target: Target) -> ActionFeedback:
        try:
            if self._pre_pose_m is None:
                return ActionFeedback(False, "pregrasp_pose_missing")
            p = self._pre_pose_m.copy()
            p[2] += self.lift_rise_m * 1000.0
            plan = self._approach_plan
            pitch = plan.pitch_deg if plan is not None and plan.mode != "top" else 85.0
            pulses = self._ik((p / 1000.0).tolist(), pitch)
            tg = {5: pulses[1], 4: pulses[2], 3: pulses[3]}
            self._publish(tg, 1.0)
            after = self.read_servos()
            ok = all(after[i]["position"] is not None for i in (2, 3, 4, 5, 6))
            return ActionFeedback(ok, "lifted", {"targets": tg, "actual": after, "approach_mode": plan.mode if plan else "top"})
        except Exception as exc:
            return ActionFeedback(False, repr(exc))

    def close(self) -> None:
        try:
            self.node.destroy_node()
            self._rclpy.shutdown()
        except Exception:
            pass


class SimulatedGraspDriver:
    """与硬件无关的闭环替身：用于验证入口、状态机、重试和多轮日志，不访问 ROS。"""
    def __init__(self, settings: FSMSettings, empty_first: bool = False, reset_wait_s: float = 0.0):
        self.settings = settings
        self.empty_first = empty_first
        self.reset_wait_s = reset_wait_s
        self.positions = {1: 200, 2: 500, 3: 111, 4: 830, 5: 598, 6: 505}
        self.cube_present = True
        self.held = False
        self.observation_count = 0
        self.pregrasp = False
        self.error_px = -98.0
        self.correction_pulses = 0
        self.close_count = 0
        self.z_mm = 98.0
        self.history: list[str] = []
        self.sim_time_s = 0.0

    def _readings(self):
        return {i: {"position": p, "temperature": 35.0 if i == 1 else 30.0} for i, p in self.positions.items()}

    def observe(self):
        self.history.append("observe")
        self.observation_count += 1
        stable = self.cube_present and self.observation_count >= 2
        return Observation(stable, self.cube_present, meta={"simulated": True, "stable_count": self.observation_count})

    def locate(self, observation):
        self.history.append("locate")
        return Target(self.cube_present, (320.0, 280.0), (0.14, 0.02, 0.05), 0.0, 0.98, {"simulated": True})

    def search_for_target(self):
        self.history.append("search_for_target")
        return ActionFeedback(self.cube_present, "sim_search", {"found": self.cube_present})

    def return_to_observe(self):
        self.history.append("return_to_observe")
        self.positions.update({1: 200, 2: 500, 3: 111, 4: 830, 5: 598, 6: 507})
        self.pregrasp = False
        self.observation_count = 0
        if self.reset_wait_s > 0:
            time.sleep(self.reset_wait_s)
        self.cube_present = True
        return ActionFeedback(True, "sim_home")

    def open_gripper(self):
        self.history.append("open_gripper")
        self.positions[1] = 201
        if self.held:
            self.held = False
            self.cube_present = True  # 仿真中视为已人工/落桌复位
        return ActionFeedback(True, "sim_open")

    def move_pregrasp(self, target):
        self.history.append("move_pregrasp")
        self.positions.update({1: 200, 2: 503, 3: 47, 4: 696, 5: 412, 6: 522})
        self.pregrasp = True
        self.error_px = -98.0
        self.correction_pulses = 0
        self.z_mm = 155.0
        return ActionFeedback(True, "sim_pregrasp")

    def measure_alignment(self):
        self.history.append("measure_alignment")
        self.sim_time_s += 0.2
        return Alignment(self.pregrasp, abs(self.error_px), self.sim_time_s, {"error_x_px": self.error_px, "error_y_px": 0.0, "error_px": self.error_px, "simulated": True})

    def nudge_center(self, alignment):
        self.history.append("nudge_center")
        delta = int(round(-self.error_px * 0.59))
        self.positions[6] += delta
        self.correction_pulses += delta
        self.error_px = -98.0 + 1.3 * self.correction_pulses
        return ActionFeedback(True, "sim_base_step", {"delta_pulses": delta, "error_px": self.error_px})

    def align_wrist(self, target):
        self.history.append("align_wrist")
        yaw = target.yaw_rad if target.yaw_rad is not None else 0.0
        delta, _, _, _ = wrist_delta_pulses(yaw, float(self.positions[2]))
        self.positions[2] += delta
        return ActionFeedback(True, "sim_wrist_rotated", {"delta_pulses": delta, "id2_actual": self.positions[2]})

    def descend(self, target):
        self.history.append("descend")
        self.positions.update({6: 575, 2: 503, 3: 126, 4: 793, 5: 430})
        self.z_mm -= 28.0
        return ActionFeedback(True, "sim_descend", {"z_mm": self.z_mm})

    def close_gripper(self):
        self.history.append("close_gripper")
        self.close_count += 1
        centered = self.pregrasp and abs(self.error_px) <= self.settings.center_tolerance_px
        if centered and self.cube_present and not (self.empty_first and self.close_count == 1):
            self.positions[1] = 438
            self.held = True
        else:
            self.positions[1] = 570
            self.held = False
        return ActionFeedback(True, "sim_close", {"held": self.held})

    def read_gripper(self):
        self.history.append("read_gripper")
        return GripperReading(self.positions[1], 34.0, {"simulated": True})

    def lift(self, target):
        self.history.append("lift")
        self.z_mm += 11.0
        return ActionFeedback(True, "sim_lift", {"z_mm": self.z_mm, "held": self.held})

    def close(self):
        pass


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="允许向实机发送运动目标")
    parser.add_argument("--cycles", type=int, default=1, help="连续抓取轮数")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--reset-wait-s", type=float, default=0.0, help="成功一轮后等待人工复位蓝块的秒数")
    parser.add_argument("--simulate", action="store_true", help="使用纯软件闭环替身，不访问 ROS/硬件")
    parser.add_argument("--simulate-empty-first", action="store_true", help="仿真首次闭合夹空以验证重试")
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--camera-once", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--camera-stream", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.camera_once:
        return camera_once()
    if args.camera_stream:
        return camera_stream()
    if not args.execute and not args.simulate:
        print("未运动。添加 --execute 才会驱动实机；先用 --camera-once 检查相机域。")
        return 2
    settings = FSMSettings(max_grasp_attempts=max(1, args.max_attempts))
    driver = (
        SimulatedGraspDriver(settings, args.simulate_empty_first, args.reset_wait_s)
        if args.simulate else LiveGraspDriver(settings)
    )
    log_path = args.log or Path(
        f"grasp-sim-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        if args.simulate else f"/tmp/realtime-grasp-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    )
    failures = 0
    try:
        for cycle in range(1, max(1, args.cycles) + 1):
            home_feedback = driver.return_to_observe()
            print(json.dumps({"cycle": cycle, "event": "start_from_observe_pose", "success": home_feedback.success, "message": home_feedback.message, "details": home_feedback.meta}, ensure_ascii=False), flush=True)
            if not home_feedback.success:
                failures += 1
                continue
            result = GraspStateMachine(driver, settings).run()
            record = {"cycle": cycle, "result": result.to_dict()}
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps({"cycle": cycle, "success": result.success, "phase": result.phase.value, "attempt": result.attempt, "reason": result.reason, "log": str(log_path)}, ensure_ascii=False), flush=True)
            if not result.success:
                failures += 1
                driver.open_gripper()
                driver.return_to_observe()
                continue
            if cycle < args.cycles:
                driver.open_gripper()
                if args.reset_wait_s > 0:
                    print(f"请在本轮抬起位置下方复位蓝块；{args.reset_wait_s:g} 秒后继续。", flush=True)
                    time.sleep(args.reset_wait_s)
                driver.return_to_observe()
    finally:
        driver.close()
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
