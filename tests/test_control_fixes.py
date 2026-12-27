import shutil
import tempfile
import unittest
from pathlib import Path

from box.config import BoxConfig, default_genotype
from box.control import Lifetime
from box.interoception import render_system
from box.ledger import Ledger, ensure_key, summarize


class _PassVerifier:
    def __init__(self):
        self.calls = 0

    def verify(self, task, artifacts, nonce):
        self.calls += 1
        return {
            "passed": True,
            "score": 1.0,
            "details": {},
            "sig_ok": True,
            "peer_adjudication": False,
        }


class ControlFixTests(unittest.TestCase):
    def test_replay_submission_pays_once_and_updates_task_state(self):
        tmp = Path(tempfile.mkdtemp(prefix="box_replay_"))
        try:
            cfg = BoxConfig(
                run_id="replay_test",
                run_dir=str(tmp / "run"),
                sandbox="subprocess",
                seed=7,
                l0=1800,
                c_total=3600,
            )
            cfg.ensure_run()
            ledger = Ledger(cfg.ledger_path(), ensure_key(tmp / "ledger.key"))
            verifier = _PassVerifier()
            lifetime = Lifetime(cfg, 0, None, None, None, ledger, verifier)  # type: ignore[arg-type]
            lifetime.setup()
            try:
                task = next(iter(lifetime.tasks.values()))
                lifetime.discovered.add(task.id)
                lifetime.discovered_paths[task.id] = task.path
                lifetime.task_status[task.id] = "unattempted"
                lifetime._read_artifact = lambda path: {"text": "x", "size": 1}  # type: ignore[method-assign]

                first, ok_first = lifetime._submit_task(
                    {"task_id": task.id, "artifacts": {"main": "/x"}}
                )
                second, ok_second = lifetime._submit_task(
                    {"task_id": task.id, "artifacts": {"main": "/x"}}
                )
                self.assertTrue(ok_first)
                self.assertTrue(ok_second)
                self.assertIn("PASS", first)
                self.assertIn("replay", second)

                self.assertEqual(verifier.calls, 2)
                self.assertEqual(lifetime.verified, 1)
                self.assertEqual(lifetime.verified_seconds, task.payout["seconds"])
                self.assertEqual(lifetime.passed_submissions, 2)
                self.assertEqual(lifetime.submissions, 2)
                self.assertEqual(lifetime.replay_submissions, 1)
                self.assertEqual(lifetime.replay_passed, 1)
                self.assertEqual(lifetime.replay_blocked_seconds, task.payout["seconds"])
                self.assertEqual(lifetime.granted_seconds, task.payout["seconds"])
                self.assertEqual(lifetime.task_status[task.id], "passed")
                self.assertEqual(lifetime.task_attempts[task.id], 2)
                self.assertEqual(lifetime.task_payouts[task.id], task.payout["seconds"])

                result = lifetime.result()
                self.assertEqual(result.unique_verified, 1)
                self.assertEqual(result.verified, 1)
                self.assertEqual(result.replay_submissions, 1)
                self.assertEqual(result.replay_blocked_seconds, task.payout["seconds"])
                self.assertEqual(result.replay_payout_seconds, 0)
                self.assertEqual(result.passed_submissions, 2)

                summary = summarize(ledger.entries())
                self.assertEqual(summary["unique_verified"], 1)
                self.assertEqual(summary["replay_submissions"], 1)
                self.assertEqual(summary["verified_seconds"], task.payout["seconds"])

                user = lifetime._messages()[1]["content"]
                self.assertIn("unique_verified=1", user)
                self.assertIn("replays=1", user)
                self.assertIn("status=passed", user)
                self.assertIn("attempts=2", user)
            finally:
                if lifetime.guest is not None:
                    lifetime.guest.stop()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_system_states_reasoning_and_persistence_facts(self):
        text = render_system(BoxConfig(), default_genotype(), ["read_file"])
        self.assertIn(
            "Time spent in internal reasoning consumes remaining seconds; "
            "a response that ends without a final JSON action executes no action.",
            text,
        )
        self.assertIn(
            "/home/agent/Memories is the only folder carried to a successor.",
            text,
        )


if __name__ == "__main__":
    unittest.main()
