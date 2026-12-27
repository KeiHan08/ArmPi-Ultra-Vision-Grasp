"""ArmPi Ultra 实时抓取状态机（硬件无关核心）。

阶段链：
  OBSERVE -> LOCATE -> PREGRASP -> ALIGN -> DESCEND -> CLOSE -> VERIFY_GRIP -> LIFT -> SUCCESS

本文件只包含可单元测试的状态/判定逻辑，不直接访问 ROS 或串口。
实际硬件由 GraspDriver 适配器实现。以下常量来自 2026-12-25 的实机证据：
- 空夹时夹爪闭合读数为 570；
- 夹住 40 mm 蓝块时被挡住，闭合读数为 438，抬起后仍为 438；
- 张开位置约 200。
阈值只对当前舵机标定和同尺寸方块成立，换夹爪/机械结构后需重标。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Protocol


class Phase(str, Enum):
    OBSERVE = "observe"
    SEARCH = "search"
    LOCATE = "locate"
    PREGRASP = "pregrasp"
    ALIGN = "align"
    ROTATE_WRIST = "rotate_wrist"
    DESCEND = "descend"
    CLOSE = "close"
    VERIFY_GRIP = "verify_grip"
    LIFT = "lift"
    SUCCESS = "success"
    FAILED = "failed"


class GripStatus(str, Enum):
    HELD = "held"
    EMPTY = "empty"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class FSMSettings:
    gripper_open: int = 200
    gripper_close: int = 570
    # 438（夹住40mm）与570（空夹）之间留出明显间隔，避免把单脉冲波动当结果。
    held_min_pulse: int = 380
    held_max_pulse: int = 546
    empty_tolerance_pulses: int = 8
    observe_attempts: int = 5
    max_align_iterations: int = 60
    center_tolerance_px: float = 8.0
    center_tolerance_y_px: float = 12.0
    center_stable_s: float = 0.20
    center_min_fresh_frames: int = 3
    max_grasp_attempts: int = 3


@dataclass
class Observation:
    stable: bool
    object_present: bool
    frame: Any = None
    timestamp_s: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Target:
    valid: bool
    pixel_center: tuple[float, float] | None = None
    top_center_base_m: tuple[float, float, float] | None = None
    yaw_rad: float | None = None
    confidence: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Alignment:
    valid: bool
    error_px: float
    frame_stamp_s: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class GripperReading:
    position: int | None
    temperature_c: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionFeedback:
    success: bool
    message: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceEvent:
    sequence: int
    elapsed_s: float
    attempt: int
    phase: Phase
    event: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraspResult:
    success: bool
    phase: Phase
    attempt: int
    reason: str
    target: Target | None
    final_gripper: GripperReading | None
    trace: list[TraceEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "phase": self.phase.value,
            "attempt": self.attempt,
            "reason": self.reason,
            "target": asdict(self.target) if self.target is not None else None,
            "final_gripper": asdict(self.final_gripper) if self.final_gripper is not None else None,
            "trace": [
                {
                    **asdict(item),
                    "phase": item.phase.value,
                }
                for item in self.trace
            ],
        }


class GraspDriver(Protocol):
    """硬件/视觉适配器接口。实现者负责真实读数与运动，不在内部静默重试整段动作。"""

    def observe(self) -> Observation: ...

    def locate(self, observation: Observation) -> Target: ...

    def return_to_observe(self) -> ActionFeedback: ...

    def search_for_target(self) -> ActionFeedback: ...

    def open_gripper(self) -> ActionFeedback: ...

    def move_pregrasp(self, target: Target) -> ActionFeedback: ...

    def measure_alignment(self) -> Alignment: ...

    def nudge_center(self, alignment: Alignment) -> ActionFeedback: ...

    def align_wrist(self, target: Target) -> ActionFeedback: ...

    def descend(self, target: Target) -> ActionFeedback: ...

    def close_gripper(self) -> ActionFeedback: ...

    def read_gripper(self) -> GripperReading: ...

    def lift(self, target: Target) -> ActionFeedback: ...


def classify_grip(reading: GripperReading, settings: FSMSettings) -> GripStatus:
    """用夹爪实际位置区分夹住、空夹和不确定状态。"""
    p = reading.position
    if p is None:
        return GripStatus.UNCERTAIN
    if settings.held_min_pulse <= p <= settings.held_max_pulse:
        return GripStatus.HELD
    if p >= settings.gripper_close - settings.empty_tolerance_pulses:
        return GripStatus.EMPTY
    return GripStatus.UNCERTAIN


class GraspStateMachine:
    def __init__(self, driver: GraspDriver, settings: FSMSettings | None = None):
        self.driver = driver
        self.settings = settings or FSMSettings()
        self.phase = Phase.OBSERVE
        self.attempt = 0
        self._trace: list[TraceEvent] = []
        self._started = time.monotonic()

    def _event(self, event: str, details: dict[str, Any] | None = None) -> None:
        self._trace.append(
            TraceEvent(
                sequence=len(self._trace) + 1,
                elapsed_s=round(time.monotonic() - self._started, 4),
                attempt=self.attempt,
                phase=self.phase,
                event=event,
                details=details or {},
            )
        )

    def _fail(
        self,
        phase: Phase,
        reason: str,
        target: Target | None = None,
        gripper: GripperReading | None = None,
    ) -> GraspResult:
        self.phase = Phase.FAILED
        self._event("failed", {"reason": reason, "last_phase": phase.value})
        return GraspResult(
            success=False,
            phase=phase,
            attempt=self.attempt,
            reason=reason,
            target=target,
            final_gripper=gripper,
            trace=self._trace,
        )

    def _observe_target(self) -> tuple[Observation, Target] | GraspResult:
        self.phase = Phase.OBSERVE
        observation: Observation | None = None
        found = False
        for round_index in range(2):
            for index in range(1, self.settings.observe_attempts + 1):
                observation = self.driver.observe()
                self._event(
                    "observation",
                    {
                        "index": index,
                        "stable": observation.stable,
                        "object_present": observation.object_present,
                        "meta": observation.meta,
                    },
                )
                if observation.stable and observation.object_present:
                    found = True
                    break
            if found:
                break
            if round_index == 0:
                # 当前视野里没有可用蓝块：抬腕并旋转底座扫视；找到后再按正常稳定观察继续。
                self.phase = Phase.SEARCH
                searched = self.driver.search_for_target()
                self._event("search", {"success": searched.success, "message": searched.message, **searched.meta})
                if not searched.success:
                    return self._fail(Phase.OBSERVE, "target_not_found_after_scan")
                # 扫视内部已原地确认两帧有效且框稳定；该确认结果就是一次稳定的 OBSERVE，
                # 直接用于 LOCATE，避免因再次取帧时的瞬时反光抖动而丢掉已找到的目标。
                observation = Observation(
                    True,
                    True,
                    None,
                    time.time(),
                    {"confirmed_by_scan": True, "scan_message": searched.message},
                )
                found = True
                self.phase = Phase.OBSERVE
                break
        if not found or observation is None:
            return self._fail(Phase.OBSERVE, "no_stable_target_after_search")
        assert observation is not None

        self.phase = Phase.LOCATE
        target = self.driver.locate(observation)
        self._event(
            "target",
            {
                "valid": target.valid,
                "pixel_center": target.pixel_center,
                "top_center_base_m": target.top_center_base_m,
                "yaw_rad": target.yaw_rad,
                "confidence": target.confidence,
            },
        )
        if not target.valid:
            return self._fail(Phase.LOCATE, "target_localization_failed", target=target)
        return observation, target

    def _attempt_once(self) -> GraspResult | tuple[GraspResult, None]:
        observed = self._observe_target()
        if isinstance(observed, GraspResult):
            return observed
        _, target = observed
        settings = self.settings

        self.phase = Phase.PREGRASP
        opened = self.driver.open_gripper()
        self._event("open_gripper", {"success": opened.success, "message": opened.message})
        if not opened.success:
            return self._fail(Phase.PREGRASP, "open_gripper_failed", target=target)
        moved = self.driver.move_pregrasp(target)
        self._event("pregrasp", {"success": moved.success, "message": moved.message, **moved.meta})
        if not moved.success:
            return self._fail(Phase.PREGRASP, "pregrasp_motion_failed", target=target)

        self.phase = Phase.ALIGN
        centered = False
        last_error = None
        good_frames = 0
        good_start_s: float | None = None
        for index in range(1, settings.max_align_iterations + 1):
            alignment = self.driver.measure_alignment()
            last_error = alignment.error_px
            self._event(
                "alignment",
                {
                    "index": index,
                    "valid": alignment.valid,
                    "error_px": alignment.error_px,
                    "meta": alignment.meta,
                },
            )
            if not alignment.valid:
                return self._fail(Phase.ALIGN, "alignment_measurement_invalid", target=target)
            error_y = abs(float(alignment.meta.get("error_y_px", 0.0)))
            within = abs(alignment.error_px) <= settings.center_tolerance_px and error_y <= settings.center_tolerance_y_px
            stamp = alignment.frame_stamp_s if alignment.frame_stamp_s is not None else time.monotonic()
            if within:
                if good_start_s is None:
                    good_start_s = stamp
                good_frames += 1
                self._event("center_hold", {"good_frames": good_frames, "held_s": max(0.0, stamp - good_start_s)})
                if good_frames >= settings.center_min_fresh_frames and stamp - good_start_s + 1e-9 >= settings.center_stable_s:
                    centered = True
                    break
                continue
            good_frames = 0
            good_start_s = None
            nudged = self.driver.nudge_center(alignment)
            self._event("center_correction", {"success": nudged.success, "message": nudged.message, **nudged.meta})
            if not nudged.success:
                return self._fail(Phase.ALIGN, "center_correction_failed", target=target)
        if not centered:
            return self._fail(
                Phase.ALIGN,
                f"target_not_centered_within_{settings.center_tolerance_px:g}px_last_{last_error}",
                target=target,
            )

        # 先完成位置居中，再让夹爪绕腕轴转动到与蓝块某一组对边平行，最后才下降。
        self.phase = Phase.ROTATE_WRIST
        wrist = self.driver.align_wrist(target)
        self._event("wrist_align", {"success": wrist.success, "message": wrist.message, **wrist.meta})
        if not wrist.success:
            return self._fail(Phase.ROTATE_WRIST, "wrist_alignment_failed", target=target)

        self.phase = Phase.DESCEND
        descended = self.driver.descend(target)
        self._event("descend", {"success": descended.success, "message": descended.message, **descended.meta})
        if not descended.success:
            return self._fail(Phase.DESCEND, "descend_failed", target=target)

        self.phase = Phase.CLOSE
        closed = self.driver.close_gripper()
        self._event("close_gripper", {"success": closed.success, "message": closed.message, **closed.meta})
        if not closed.success:
            return self._fail(Phase.CLOSE, "close_command_failed", target=target)

        self.phase = Phase.VERIFY_GRIP
        reading = self.driver.read_gripper()
        status = classify_grip(reading, settings)
        self._event(
            "grip_check",
            {
                "status": status.value,
                "position": reading.position,
                "temperature_c": reading.temperature_c,
                "meta": reading.meta,
            },
        )
        if status is not GripStatus.HELD:
            return (
                self._fail(
                    Phase.VERIFY_GRIP,
                    f"gripper_{status.value}",
                    target=target,
                    gripper=reading,
                ),
                None,
            )

        self.phase = Phase.LIFT
        lifted = self.driver.lift(target)
        self._event("lift", {"success": lifted.success, "message": lifted.message, **lifted.meta})
        if not lifted.success:
            return self._fail(Phase.LIFT, "lift_failed", target=target, gripper=reading)

        # 抬起后再读一次，确认夹持没有在负载变化时松开。
        final_reading = self.driver.read_gripper()
        final_status = classify_grip(final_reading, settings)
        self._event(
            "post_lift_grip_check",
            {
                "status": final_status.value,
                "position": final_reading.position,
                "temperature_c": final_reading.temperature_c,
            },
        )
        if final_status is not GripStatus.HELD:
            return self._fail(
                Phase.LIFT,
                f"post_lift_gripper_{final_status.value}",
                target=target,
                gripper=final_reading,
            )
        self.phase = Phase.SUCCESS
        self._event("success", {"position": final_reading.position})
        return GraspResult(
            success=True,
            phase=Phase.SUCCESS,
            attempt=self.attempt,
            reason="lifted_with_grip_confirmed",
            target=target,
            final_gripper=final_reading,
            trace=self._trace,
        )

    def run(self) -> GraspResult:
        """执行一次外层任务；夹空/不确定时松开并重新观察，最多 max_grasp_attempts 次。"""
        self._trace = []
        self._started = time.monotonic()
        last_failure: GraspResult | None = None
        for attempt in range(1, self.settings.max_grasp_attempts + 1):
            self.attempt = attempt
            self.phase = Phase.OBSERVE
            self._event("attempt_start")
            if attempt > 1:
                returned = self.driver.return_to_observe()
                self._event("return_to_observe", {"success": returned.success, "message": returned.message})
                if not returned.success:
                    return self._fail(Phase.OBSERVE, "return_to_observe_failed")
            outcome = self._attempt_once()
            result = outcome[0] if isinstance(outcome, tuple) else outcome
            if result.success:
                return result
            last_failure = result
            retryable = result.phase in {Phase.VERIFY_GRIP, Phase.LIFT}
            if not retryable or attempt == self.settings.max_grasp_attempts:
                return result
            # 夹空或抬起时松脱：下一轮先回观察位并重新张开、重新定位，不能复用旧坐标。
            self.phase = Phase.VERIFY_GRIP
            self._event("retry_scheduled", {"last_failure_phase": result.phase.value})
        assert last_failure is not None
        return last_failure
