"""ArmPi Ultra 树莓派本机终端的视觉抓取按键控制。

在容器 ArmPiUltra 内运行（ROS_DOMAIN_ID=71）：
  H / h  中止当前自动抓取并回观察位 home
  Space  从观察位开始一次自动抓取
  S / s  中止当前自动抓取并松开夹爪
  Q / q  退出程序

这是软件层的任务取消与目标切换，不是硬件急停。运行期间不要同时启动另一份抓取程序。
"""
from __future__ import annotations

import os
import select
import sys
import termios
import threading
import time
import tty
import json
from pathlib import Path
from dataclasses import asdict
import argparse
import queue

from grasp_fsm import FSMSettings, GraspStateMachine
from realtime_grasp import GraspCancelled, LiveGraspDriver


KEYBOARD_LOG = Path("/tmp/keyboard-grasp.jsonl")


def append_log(event: str, **details) -> None:
    try:
        with KEYBOARD_LOG.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time": time.time(), "event": event, **details}, ensure_ascii=False) + "\n")
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="ArmPi Ultra 键盘与网页抓取控制")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-dashboard", action="store_true")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = FSMSettings(max_grasp_attempts=2)
    cancel = threading.Event()
    driver = LiveGraspDriver(settings, cancel_event=cancel)
    dashboard = None
    if not args.no_dashboard:
        try:
            from dashboard import GraspDashboard
            dashboard = GraspDashboard(port=args.port)
            dashboard.start()
            # 控制与监控共享持续流的原始帧；每次测量仍只接受时间戳更新的下一帧。
            driver.live_frame_source = dashboard.wait_raw_frame
        except Exception as exc:
            print(f"[界面] 启动失败（键盘抓取仍可用）: {exc}", flush=True)
            dashboard = None
    worker: threading.Thread | None = None
    last_result: list[object] = []
    active_machine: list[GraspStateMachine | None] = [None]
    printed_events = 0
    holding = [False]

    def run_grasp() -> None:
        nonlocal dashboard
        try:
            if dashboard:
                dashboard.update_state("home", "抓取前回观察位并自动居中")
            home = driver.return_to_observe()
            if not home.success:
                print("\n[抓取] 回观察位失败:", home.message, home.meta, flush=True)
                append_log("home_failed", message=home.message, meta=home.meta)
                if dashboard:
                    dashboard.update_state("failed", "回观察位失败: " + home.message)
                return
            machine = GraspStateMachine(driver, settings)
            active_machine[0] = machine
            result = machine.run()
            last_result.append(result)
            if result.success:
                holding[0] = True
            if dashboard:
                dashboard.update_state("success" if result.success else "failed", result.reason + (f" · 夹爪 {result.final_gripper.position}" if result.final_gripper and result.final_gripper.position is not None else ""))
            append_log("grasp_result", result=result.to_dict())
            print(f"\n[抓取] success={result.success} phase={result.phase.value} attempt={result.attempt} reason={result.reason}", flush=True)
        except GraspCancelled:
            machine = active_machine[0]
            phase = machine.phase.value if machine is not None else "unknown"
            trace = []
            if machine is not None:
                trace = [{**asdict(item), "phase": item.phase.value} for item in list(machine._trace)]
            append_log("grasp_cancelled", phase=phase, trace=trace)
            if dashboard:
                dashboard.update_state("cancelled", f"已在 {phase} 阶段取消")
            print(f"\n[抓取] 已取消当前自动循环，取消前阶段={phase}，事件数={len(trace)}", flush=True)
        except BaseException as exc:
            append_log("grasp_exception", error=f"{type(exc).__name__}: {exc}")
            if dashboard:
                dashboard.update_state("failed", f"{type(exc).__name__}: {exc}")
            print(f"\n[抓取] 线程异常 {type(exc).__name__}: {exc}", flush=True)

    def stop_worker(timeout: float = 12.0) -> bool:
        nonlocal worker
        if worker is None or not worker.is_alive():
            worker = None
            return True
        cancel.set()
        worker.join(timeout=timeout)
        if worker.is_alive():
            print("\n[警告] 当前动作仍在完成，暂不并发下发 home/开爪。请稍后再按。", flush=True)
            return False
        worker = None
        cancel.clear()
        return True

    print("ArmPi Ultra 视觉抓取键盘控制")
    print("  H = 取消并回 home    Space = 抓取一次    S = 取消并松开夹爪    Q = 退出")
    if dashboard:
        print(f"  实时监控界面: http://127.0.0.1:{args.port}  （树莓派桌面浏览器打开；VNC 远程桌面内同样使用 localhost）", flush=True)
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            if worker is not None and not worker.is_alive():
                worker.join()
                worker = None
                active_machine[0] = None
                print("[就绪] H 回home / Space 抓取 / S 松爪 / Q 退出", flush=True)
            machine = active_machine[0]
            if worker is not None and worker.is_alive() and machine is not None:
                if dashboard:
                    dashboard.update_state(machine.phase.value, "自动抓取执行中")
                trace = list(machine._trace)
                while printed_events < len(trace):
                    item = trace[printed_events]
                    printed_events += 1
                    concise = {}
                    for key in ("index", "valid", "error_px", "error_y_px", "status", "position", "success", "message", "delta_pulses", "step_mm", "reason", "good_frames", "held_s", "block_deg", "jaw_deg_before", "error_deg", "id2_target", "id2_actual", "approach_mode", "pitch_deg", "radial_m", "aligned_by"):
                        if key in item.details:
                            concise[key] = item.details[key]
                        elif key == "error_y_px" and isinstance(item.details.get("meta"), dict):
                            concise[key] = item.details["meta"].get("error_y_px")
                        elif key == "delta_pulses" and isinstance(item.details.get("meta"), dict):
                            concise[key] = item.details["meta"].get("delta_pulses")
                    print(f"  [{item.phase.value}] {item.event} {concise}", flush=True)
            key = None
            if dashboard is not None:
                try:
                    action = dashboard.commands.get_nowait()
                    key = {"home": "h", "grasp": " ", "open": "s", "quit": "q"}[action]
                except queue.Empty:
                    pass
            if key is None:
                readable, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not readable:
                    continue
                key = os.read(fd, 1).decode("utf-8", errors="ignore").lower()
            if key == "\x03" or key == "q":
                print("\n退出键盘控制。", flush=True)
                if worker is not None and worker.is_alive():
                    cancel.set()
                    worker.join(timeout=8.0)
                break
            if key == "h":
                print("\n[H] 停止自动循环并回 home…", flush=True)
                if dashboard:
                    dashboard.update_state("home", "停止任务并回观察位")
                if stop_worker():
                    feedback = driver.return_to_observe()
                    if feedback.success:
                        holding[0] = False
                    if dashboard:
                        dashboard.update_state("ready" if feedback.success else "failed", "已回观察位" if feedback.success else feedback.message)
                    print("[H] 结果:", feedback.success, feedback.message, feedback.meta, flush=True)
            elif key == " ":
                if worker is not None and worker.is_alive():
                    print("\n[Space] 当前抓取仍在执行；按 H 可取消。", flush=True)
                    continue
                if holding[0]:
                    print("\n[Space] 当前夹爪仍夹着蓝块。请先按 S 松开、把蓝块放回观察区，再按 Space。", flush=True)
                    continue
                cancel.clear()
                printed_events = 0
                active_machine[0] = None
                worker = threading.Thread(target=run_grasp, name="grasp-cycle", daemon=True)
                worker.start()
                if dashboard:
                    dashboard.update_state("starting", "准备回观察位并开始抓取")
                print("\n[Space] 开始一次自动抓取。", flush=True)
            elif key == "s":
                print("\n[S] 停止自动循环并松开夹爪…", flush=True)
                if dashboard:
                    dashboard.update_state("opening", "停止任务并松开夹爪")
                if stop_worker():
                    feedback = driver.open_gripper()
                    if feedback.success:
                        holding[0] = False
                    if dashboard:
                        dashboard.update_state("ready" if feedback.success else "failed", "夹爪已松开" if feedback.success else feedback.message)
                    print("[S] 结果:", feedback.success, feedback.message, feedback.meta, flush=True)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        if worker is not None and worker.is_alive():
            cancel.set()
            worker.join(timeout=8.0)
        if dashboard is not None:
            dashboard.close()
        driver.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
