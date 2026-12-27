from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "realtime_grasp.py"


class RuntimeIntegrationTests(unittest.TestCase):
    def _run(self, *extra):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "run.jsonl"
            completed = subprocess.run(
                [sys.executable, "-B", str(RUNTIME), "--simulate", "--log", str(log), *extra],
                cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
            )
            records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        return completed, records

    def test_cli_runs_two_complete_cycles_and_writes_jsonl(self):
        completed, records = self._run("--cycles", "2", "--max-attempts", "2")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(len(records), 2)
        self.assertEqual([r["cycle"] for r in records], [1, 2])
        for record in records:
            result = record["result"]
            self.assertTrue(result["success"])
            self.assertEqual(result["phase"], "success")
            self.assertEqual(result["attempt"], 1)
            self.assertEqual(result["final_gripper"]["position"], 438)
            self.assertIn("lift", [e["event"] for e in result["trace"]])
        output = [
            item for line in completed.stdout.splitlines()
            if line.startswith("{")
            for item in [json.loads(line)]
            if "event" not in item
        ]
        self.assertEqual([item["cycle"] for item in output], [1, 2])
        self.assertTrue(all(item["success"] for item in output))

    def test_empty_first_closure_returns_home_reobserves_and_succeeds(self):
        completed, records = self._run("--cycles", "1", "--max-attempts", "2", "--simulate-empty-first")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = records[0]["result"]
        self.assertTrue(result["success"])
        self.assertEqual(result["attempt"], 2)
        events = [e["event"] for e in result["trace"]]
        self.assertIn("retry_scheduled", events)
        self.assertIn("return_to_observe", events)
        # 第二次尝试重新观察、重新居中并再次下降，不能复用第一次的位置。
        self.assertEqual(events.count("attempt_start"), 2)
        self.assertEqual(events.count("pregrasp"), 2)
        self.assertEqual(events.count("lift"), 1)
        self.assertEqual(events.count("success"), 1)

    def test_without_execute_or_simulate_refuses_hardware_motion(self):
        completed = subprocess.run(
            [sys.executable, "-B", str(RUNTIME)],
            cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("--execute", completed.stdout)


if __name__ == "__main__":
    unittest.main()
