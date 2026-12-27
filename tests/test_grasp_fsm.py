from __future__ import annotations

from dataclasses import replace
import math
import unittest

from grasp_fsm import (
    ActionFeedback,
    Alignment,
    FSMSettings,
    GripStatus,
    GripperReading,
    GraspDriver,
    GraspStateMachine,
    Observation,
    Phase,
    Target,
    classify_grip,
)
from realtime_grasp import choose_approach_plan, wrist_delta_pulses


class FakeDriver(GraspDriver):
    def __init__(self):
        self.calls = []
        self.observations = [Observation(True, True, meta={"frame": 1})]
        self.target = Target(True, (320.0, 280.0), (0.14, 0.03, 0.05), 0.0, 0.95)
        self.alignments = [Alignment(True, 2.0)]
        self.grip_after_close = [GripperReading(438, 31)]
        self.fail_at = set()
        self.correction_ok = True
        self.clock = 0.0

    def _record(self, name):
        self.calls.append(name)
        return ActionFeedback(name not in self.fail_at, name)

    def observe(self):
        self.calls.append("observe")
        return self.observations.pop(0) if len(self.observations) > 1 else self.observations[0]

    def locate(self, observation):
        self.calls.append("locate")
        return self.target

    def return_to_observe(self):
        return self._record("return_to_observe")

    def search_for_target(self):
        return self._record("search_for_target")

    def open_gripper(self):
        return self._record("open_gripper")

    def move_pregrasp(self, target):
        return self._record("move_pregrasp")

    def measure_alignment(self):
        self.calls.append("measure_alignment")
        self.clock += 0.2
        item = self.alignments.pop(0) if len(self.alignments) > 1 else self.alignments[0]
        return replace(item, frame_stamp_s=self.clock)

    def nudge_center(self, alignment):
        return ActionFeedback(self.correction_ok, "nudge")

    def align_wrist(self, target):
        return self._record("align_wrist")

    def descend(self, target):
        return self._record("descend")

    def close_gripper(self):
        return self._record("close_gripper")

    def read_gripper(self):
        self.calls.append("read_gripper")
        return self.grip_after_close.pop(0) if len(self.grip_after_close) > 1 else self.grip_after_close[0]

    def lift(self, target):
        return self._record("lift")


class GripClassifierTests(unittest.TestCase):
    def test_evidence_positions(self):
        settings = FSMSettings()
        self.assertEqual(classify_grip(GripperReading(438, 34), settings), GripStatus.HELD)
        self.assertEqual(classify_grip(GripperReading(570, 27), settings), GripStatus.EMPTY)
        self.assertEqual(classify_grip(GripperReading(None), settings), GripStatus.UNCERTAIN)
        self.assertEqual(classify_grip(GripperReading(300), settings), GripStatus.UNCERTAIN)
        self.assertEqual(classify_grip(GripperReading(556), settings), GripStatus.UNCERTAIN)


class WristAlignmentTests(unittest.TestCase):
    def test_rotated_cube_30deg_commands_clockwise_wrist_rotation(self):
        delta, block, jaw, error = wrist_delta_pulses(math.radians(30.0), 503.0)
        self.assertAlmostEqual(block, 30.0, places=6)
        self.assertAlmostEqual(jaw, 1.35, places=6)
        self.assertAlmostEqual(error, 28.65, places=6)
        self.assertEqual(delta, 119)

    def test_square_90deg_symmetry_chooses_nearest_parallel_side(self):
        rad = math.radians
        self.assertEqual(wrist_delta_pulses(rad(30.0), 623.0)[0], -1)   # 已近似对齐
        self.assertAlmostEqual(abs(wrist_delta_pulses(rad(-44.0), 503.0)[3]), 44.65, places=6)
        # 方块旋转90°后目标方向等价，不应要求腕部整圈转动。
        a = wrist_delta_pulses(rad(20.0), 503.0)[0]
        b = wrist_delta_pulses(rad(110.0), 503.0)[0]
        self.assertEqual(a, b)


class ApproachPlanTests(unittest.TestCase):
    def test_near_target_preserves_top_down_geometry(self):
        plan = choose_approach_plan((0.14, 0.02, 0.05))
        self.assertEqual(plan.mode, "top")
        self.assertEqual(plan.pitch_deg, 85.0)
        for got, want in zip(plan.pre_target_m, (0.14, 0.02, 0.06)):
            self.assertAlmostEqual(got, want, places=9)
        self.assertEqual(plan.approach_axis, (0.0, 0.0, -1.0))

    def test_medium_distance_uses_oblique_approach_ray(self):
        plan = choose_approach_plan((0.26, 0.0, 0.05))
        self.assertEqual(plan.mode, "oblique")
        self.assertEqual(plan.pitch_deg, 60.0)
        self.assertLess(plan.pre_target_m[0], plan.grasp_target_m[0])
        self.assertGreater(plan.pre_target_m[2], plan.grasp_target_m[2])
        self.assertAlmostEqual(plan.approach_axis[0], 0.5, places=6)
        # 斜抓实机仍偏高约50mm：终点从顶面下56mm继续下调到106mm；仍走90mm行程。
        self.assertAlmostEqual(plan.grasp_target_m[2], -0.056, places=6)
        self.assertEqual(plan.travel_m, 0.090)
        # 抓取点 = 预抓取点 + 接近轴 × 行程
        for got, pre, axis in zip(plan.grasp_target_m, plan.pre_target_m, plan.approach_axis):
            self.assertAlmostEqual(got, pre + axis * plan.travel_m, places=9)

    def test_far_target_uses_low_angle_not_vertical(self):
        plan = choose_approach_plan((0.0, -0.34, 0.05))
        self.assertEqual(plan.mode, "low_angle")
        self.assertEqual(plan.pitch_deg, 30.0)
        self.assertLess(plan.approach_axis[2], 0.0)
        self.assertAlmostEqual(plan.approach_axis[1], -math.cos(math.radians(30)), places=6)
        self.assertAlmostEqual(plan.grasp_target_m[2], -0.006, places=6)
        self.assertEqual(plan.travel_m, 0.110)


class GraspStateMachineTests(unittest.TestCase):
    def test_success_runs_complete_phase_chain(self):
        driver = FakeDriver()
        driver.grip_after_close = [GripperReading(438, 31), GripperReading(438, 34)]
        result = GraspStateMachine(driver).run()
        self.assertTrue(result.success)
        self.assertEqual(result.phase, Phase.SUCCESS)
        self.assertEqual(result.attempt, 1)
        self.assertEqual(result.final_gripper.position, 438)
        self.assertEqual(
            driver.calls,
            ["observe", "locate", "open_gripper", "move_pregrasp"]
            + ["measure_alignment"] * 3
            + ["align_wrist", "descend", "close_gripper", "read_gripper", "lift", "read_gripper"],
        )
        events = [item.event for item in result.trace]
        self.assertIn("success", events)
        self.assertEqual(result.to_dict()["phase"], "success")

    def test_center_loop_corrects_until_within_tolerance(self):
        driver = FakeDriver()
        driver.alignments = [Alignment(True, 40.0), Alignment(True, 15.0), Alignment(True, 3.0)]
        driver.grip_after_close = [GripperReading(438), GripperReading(438)]
        result = GraspStateMachine(driver).run()
        self.assertTrue(result.success)
        # 两次偏离修正 + 三张新帧、跨度0.2秒的低延迟稳定确认。
        self.assertEqual(driver.calls.count("measure_alignment"), 5)
        self.assertEqual([e for e in result.trace if e.event == "center_correction"].__len__(), 2)

    def test_empty_grasp_retries_after_opening_and_reobservation(self):
        driver = FakeDriver()
        settings = FSMSettings(max_grasp_attempts=2)
        # First attempt empty, second attempt held through lift.
        driver.grip_after_close = [GripperReading(570, 27), GripperReading(438, 31), GripperReading(438, 34)]
        result = GraspStateMachine(driver, settings).run()
        self.assertTrue(result.success)
        self.assertEqual(result.attempt, 2)
        self.assertEqual(driver.calls.count("observe"), 2)
        # 第一次张开后空夹；重试前先回观察位，再按下一轮流程张开。
        self.assertEqual(driver.calls.count("open_gripper"), 2)
        self.assertEqual(driver.calls.count("return_to_observe"), 1)
        failures = [e for e in result.trace if e.event == "failed"]
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0].details["last_phase"], Phase.VERIFY_GRIP.value)
        self.assertIn("retry_scheduled", [e.event for e in result.trace])

    def test_empty_exhausts_attempts_without_lifting(self):
        driver = FakeDriver()
        driver.grip_after_close = [GripperReading(570, 27)] * 3
        result = GraspStateMachine(driver, FSMSettings(max_grasp_attempts=2)).run()
        self.assertFalse(result.success)
        self.assertEqual(result.phase, Phase.VERIFY_GRIP)
        self.assertEqual(result.reason, "gripper_empty")
        self.assertEqual(result.attempt, 2)
        self.assertEqual(driver.calls.count("lift"), 0)
        self.assertEqual(driver.calls.count("observe"), 2)

    def test_uncertain_gripper_reading_is_not_treated_as_held(self):
        driver = FakeDriver()
        driver.grip_after_close = [GripperReading(None)] * 3
        result = GraspStateMachine(driver, FSMSettings(max_grasp_attempts=1)).run()
        self.assertFalse(result.success)
        self.assertEqual(result.reason, "gripper_uncertain")
        self.assertEqual(driver.calls.count("lift"), 0)

    def test_post_lift_release_is_failure_and_retryable(self):
        driver = FakeDriver()
        settings = FSMSettings(max_grasp_attempts=2)
        # First close looks held but after lift gripper reports empty; second succeeds.
        driver.grip_after_close = [
            GripperReading(438), GripperReading(570),
            GripperReading(438), GripperReading(438),
        ]
        result = GraspStateMachine(driver, settings).run()
        self.assertTrue(result.success)
        self.assertEqual(result.attempt, 2)
        self.assertEqual(driver.calls.count("lift"), 2)
        self.assertIn("post_lift_gripper_empty", [e.details.get("reason") for e in result.trace])

    def test_observation_must_be_stable(self):
        driver = FakeDriver()
        driver.observations = [
            Observation(False, False), Observation(False, True),
            Observation(True, False), Observation(True, True),
        ]
        driver.grip_after_close = [GripperReading(438), GripperReading(438)]
        result = GraspStateMachine(driver, FSMSettings(observe_attempts=4)).run()
        self.assertTrue(result.success)
        self.assertEqual(
            [e.details.get("index") for e in result.trace if e.event == "observation"],
            [1, 2, 3, 4],
        )

    def test_no_motion_on_target_localization_failure(self):
        driver = FakeDriver()
        driver.target = Target(False)
        result = GraspStateMachine(driver).run()
        self.assertFalse(result.success)
        self.assertEqual(result.phase, Phase.LOCATE)
        self.assertEqual(driver.calls, ["observe", "locate"])

    def test_missing_target_triggers_search_then_normal_grasp(self):
        driver = FakeDriver()
        invalid = Observation(False, False)
        driver.observations = [invalid] * 5 + [Observation(True, True), Observation(True, True)]
        driver.grip_after_close = [GripperReading(438), GripperReading(438)]
        result = GraspStateMachine(driver, FSMSettings(observe_attempts=5)).run()
        self.assertTrue(result.success)
        self.assertEqual(driver.calls.count("search_for_target"), 1)
        self.assertIn("search", [e.event for e in result.trace])
        self.assertEqual(driver.calls.count("open_gripper"), 1)

    def test_alignment_failure_blocks_descend(self):
        driver = FakeDriver()
        driver.alignments = [Alignment(True, 40.0)]
        driver.correction_ok = False
        result = GraspStateMachine(driver, FSMSettings(max_align_iterations=3)).run()
        self.assertFalse(result.success)
        self.assertEqual(result.phase, Phase.ALIGN)
        self.assertEqual(result.reason, "center_correction_failed")
        self.assertEqual(driver.calls.count("descend"), 0)
        self.assertEqual(driver.calls.count("close_gripper"), 0)

    def test_alignment_tolerance_never_reached_blocks_grasp(self):
        driver = FakeDriver()
        driver.alignments = [Alignment(True, 30.0)] * 10
        result = GraspStateMachine(driver, FSMSettings(max_align_iterations=3)).run()
        self.assertFalse(result.success)
        self.assertIn("target_not_centered", result.reason)
        self.assertEqual(driver.calls.count("descend"), 0)

    def test_motion_failure_stops_subsequent_phases(self):
        driver = FakeDriver()
        driver.fail_at.add("descend")
        result = GraspStateMachine(driver).run()
        self.assertFalse(result.success)
        self.assertEqual(result.phase, Phase.DESCEND)
        self.assertEqual(driver.calls.count("close_gripper"), 0)
        self.assertEqual(driver.calls.count("lift"), 0)


if __name__ == "__main__":
    unittest.main()
