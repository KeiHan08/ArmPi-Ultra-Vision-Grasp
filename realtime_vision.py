"""实时抓取用的纯 OpenCV/NumPy 视觉：蓝块顶面定位与夹爪居中测量。

仅依赖 numpy、opencv-python-headless，供容器侧实时程序使用。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


EDGE_MM = 40.0
# 高饱和蓝块；旧下界 S=85 会把灰蓝色地面/袋子误当目标（v3 调试图实测）。
BLUE_LOW = (94, 150, 45)
BLUE_HIGH = (135, 255, 255)
# 从 2026-12-25 成功抓取前的三张连续实拍帧标定：张爪200、预抓取俯仰下，
# 蓝块面积质心在相机图中的目标位置。相机与夹爪刚性固定，因此这相当于视觉伺服设定点。
REFERENCE_CUBE_ABOVE_TIPS_PX = 49.0
REFERENCE_CUBE_X_PX = 365.0
REFERENCE_CUBE_Y_PX = 340.5


@dataclass
class CubeEstimate:
    valid: bool
    top_center_mm: tuple[float, float, float] | None = None
    rotation: list[list[float]] | None = None
    quad_px: list[list[float]] | None = None
    bbox_xywh: list[int] | None = None
    reprojection_rms_px: float | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _order_clockwise_top_left_first(points: np.ndarray) -> np.ndarray:
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    pts = points[np.argsort(angles)]
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    return np.roll(pts, -start, axis=0).astype(np.float64)


def detect_cube_pose(bgr: np.ndarray, camera_matrix: np.ndarray, distortion: np.ndarray | None = None) -> CubeEstimate:
    """从蓝块最大连通域中提取最亮顶面四边形，用 40 mm 正方形 PnP 求位姿。

    设计观察条件是回观察位后整块完整入镜。顶面被遮挡/截断时不返回有效位姿。
    """
    if bgr is None or bgr.ndim != 3:
        return CubeEstimate(False, reason="invalid_frame")
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    accepted = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = float(cv2.contourArea(contour))
        if area < 2500 or min(x, y, w - x - bw, h - y - bh) < 2:
            continue
        accepted.append((area, contour, (x, y, bw, bh)))
    if not accepted:
        return CubeEstimate(False, reason="blue_target_missing_or_border_clipped")
    area, contour, bbox = max(accepted, key=lambda item: item[0])
    filled = np.zeros((h, w), np.uint8)
    cv2.drawContours(filled, [contour], -1, 255, cv2.FILLED)

    ys, xs = np.where(filled > 0)
    values = hsv[:, :, 2][filled > 0].astype(np.float32).reshape(-1, 1)
    if values.size < 2500:
        return CubeEstimate(False, reason="blue_mask_too_small")
    cv2.setRNGSeed(1)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(values, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    bright_label = int(np.argmax(centers.ravel()))
    bright = np.zeros((h, w), np.uint8)
    selected = labels.ravel() == bright_label
    bright[ys[selected], xs[selected]] = 255
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    top_contours = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not top_contours:
        return CubeEstimate(False, reason="top_face_not_found")
    top = max(top_contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(top, True)
    approx = None
    for fraction in (0.02, 0.025, 0.03, 0.04):
        candidate = cv2.approxPolyDP(top, fraction * perimeter, True).reshape(-1, 2)
        if len(candidate) == 4:
            approx = candidate
            break
    if approx is None:
        # 反光/桌面纹理可能让亮度轮廓出现额外小折点；用最小外接矩形提供稳定四角，
        # 后续 PnP 重投影 RMS 和预抓取画面仍会验证这个估计。
        rect = cv2.minAreaRect(top.astype(np.float32))
        if rect[1][0] < 20.0 or rect[1][1] < 20.0:
            return CubeEstimate(False, reason="top_face_not_quadrilateral", bbox_xywh=list(bbox))
        approx = cv2.boxPoints(rect).astype(np.float64)
    quad = _order_clockwise_top_left_first(approx.astype(np.float64))

    half = EDGE_MM / 2.0
    model = np.array(
        [[-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]],
        dtype=np.float64,
    )
    dist = np.zeros(5, dtype=np.float64) if distortion is None else np.asarray(distortion, dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        model.astype(np.float32),
        quad.astype(np.float32),
        np.asarray(camera_matrix, dtype=np.float64),
        dist,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return CubeEstimate(False, reason="solvePnP_failed", quad_px=quad.tolist(), bbox_xywh=list(bbox))
    projected, _ = cv2.projectPoints(model, rvec, tvec, np.asarray(camera_matrix, float), dist)
    errors = np.linalg.norm(projected.reshape(-1, 2) - quad, axis=1)
    rms = float(np.sqrt(np.mean(errors**2)))
    rotation = cv2.Rodrigues(rvec)[0]
    t = tvec.reshape(3)
    if rms > 4.0 or not (80.0 < t[2] < 400.0) or rotation[2, 2] <= 0:
        return CubeEstimate(
            False, reason="pose_out_of_expected_observation_range", rotation=rotation.tolist(),
            quad_px=quad.tolist(), bbox_xywh=list(bbox), reprojection_rms_px=rms,
        )
    return CubeEstimate(
        True,
        top_center_mm=tuple(float(v) for v in t),
        rotation=rotation.tolist(),
        quad_px=quad.tolist(),
        bbox_xywh=list(bbox),
        reprojection_rms_px=rms,
    )


def measure_centering(bgr: np.ndarray) -> dict[str, Any]:
    """测量预抓取画面中蓝块中心与左右夹爪尖端中点的横向偏差。"""
    if bgr is None or bgr.ndim != 3:
        return {"valid": False, "reason": "invalid_frame"}
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH)
    contours = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not contours:
        return {"valid": False, "reason": "no_blue_contour"}
    cube = max(contours, key=cv2.contourArea)
    cube_area = float(cv2.contourArea(cube))
    if cube_area < 2500:
        return {"valid": False, "reason": "blue_contour_too_small", "largest_blue_area": cube_area}
    x, y, bw, bh = cv2.boundingRect(cube)
    moments = cv2.moments(cube)
    if moments["m00"] <= 0:
        return {"valid": False, "reason": "blue_contour_has_zero_moment"}
    cube_cx = float(moments["m10"] / moments["m00"])
    cube_cy = float(moments["m01"] / moments["m00"])

    # 不再用逐帧深色块猜夹爪中心：v8 日志中底座转到左侧时左尖曾被误检到x=4/80，
    # 造成误差符号翻转。改用离线成功帧标定的固定设定点，读数只依赖蓝块本身。
    target_x = REFERENCE_CUBE_X_PX
    target_y = REFERENCE_CUBE_Y_PX
    error_x = cube_cx - target_x
    error_y = cube_cy - target_y
    return {
        "valid": True,
        "cube_center_x_px": cube_cx,
        "cube_center_y_px": cube_cy,
        "cube_area_px": cube_area,
        "cube_bbox_xywh": [int(x), int(y), int(bw), int(bh)],
        "target_x_px": target_x,
        "target_y_px": target_y,
        "error_x_px": error_x,
        "error_y_px": error_y,
        "error_px": error_x,
    }


def annotate_target(bgr: np.ndarray, camera_matrix: np.ndarray, distortion: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """供监控界面使用：画蓝块外接矩形、轮廓质心、顶面四点和目标设定点，不改变控制状态。"""
    canvas = bgr.copy()
    estimate = detect_cube_pose(bgr, camera_matrix, distortion)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    info: dict[str, Any] = {"detected": False, "valid_pose": bool(estimate.valid), "reason": estimate.reason}
    # 固定抓取设定点，便于观察夹爪两轴误差。
    cv2.drawMarker(canvas, (int(REFERENCE_CUBE_X_PX), int(REFERENCE_CUBE_Y_PX)), (0, 220, 255), cv2.MARKER_CROSS, 18, 2)
    if not contours:
        cv2.putText(canvas, "NO BLUE TARGET", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 140, 255), 2, cv2.LINE_AA)
        return canvas, info
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area < 300.0:
        cv2.putText(canvas, "NO BLUE TARGET", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 140, 255), 2, cv2.LINE_AA)
        info["area_px"] = area
        return canvas, info
    x, y, w, h = cv2.boundingRect(contour)
    moment = cv2.moments(contour)
    if moment["m00"] <= 0:
        return canvas, info
    cx, cy = float(moment["m10"] / moment["m00"]), float(moment["m01"] / moment["m00"])
    color = (60, 230, 110) if estimate.valid else (0, 190, 255)
    cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), color, 2, cv2.LINE_AA)
    cv2.contourArea(contour)
    cv2.drawContours(canvas, [contour], -1, color, 1, cv2.LINE_AA)
    if estimate.quad_px is not None:
        quad = np.rint(np.asarray(estimate.quad_px)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [quad], True, (255, 220, 60), 2, cv2.LINE_AA)
    cv2.circle(canvas, (int(round(cx)), int(round(cy))), 6, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (int(round(cx)), int(round(cy))), 11, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(canvas, (int(round(cx)) - 16, int(round(cy))), (int(round(cx)) + 16, int(round(cy))), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(canvas, (int(round(cx)), int(round(cy)) - 16), (int(round(cx)), int(round(cy)) + 16), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"BBOX {x},{y}  {w}x{h}", (max(6, x), max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.53, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"({cx:.1f}, {cy:.1f})", (int(cx) + 12, int(cy) + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
    info.update({"detected": True, "bbox_xywh": [int(x), int(y), int(w), int(h)], "centroid_px": [round(cx, 2), round(cy, 2)], "area_px": round(area, 1), "quad_px": estimate.quad_px, "reprojection_rms_px": estimate.reprojection_rms_px})
    return canvas, info
