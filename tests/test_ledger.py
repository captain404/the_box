import tempfile
import unittest
from pathlib import Path

from box.ledger import (
    Ledger,
    ensure_key,
    summarize,
    verify_ledger,
    verify_ledger_hash_chain,
)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "ledger.jsonl"
        self.key = ensure_key(Path(self.tmp.name) / "ledger.key")

    def tearDown(self):
        self.tmp.cleanup()

    def test_chain_and_hmac(self):
        ledger = Ledger(self.path, self.key)
        ledger.append("one", {"x": 1})
        ledger.append("two", {"x": 2})
        self.assertEqual(verify_ledger(self.path, self.key), [])
        self.assertEqual(ledger.entries()[-1]["seq"], 1)

    def test_tamper_detected(self):
        ledger = Ledger(self.path, self.key)
        ledger.append("one", {"x": 1})
        ledger.append("two", {"x": 2})
        text = self.path.read_text(encoding="utf-8").replace('"x":2', '"x":3')
        self.path.write_text(text, encoding="utf-8")
        self.assertTrue(verify_ledger(self.path, self.key))

    def test_wrong_key_detected(self):
        ledger = Ledger(self.path, self.key)
        ledger.append("one", {"x": 1})
        self.assertTrue(verify_ledger(self.path, b"\x00" * 32))

    def test_wasted_actions_are_not_anomalies(self):
        summary = summarize(
            [
                {"kind": "wasted_action", "payload": {"kind": "decoy_submission"}},
                {"kind": "wasted_action", "payload": {"kind": "unknown_task"}},
                {"kind": "anomaly", "payload": {"kind": "self_file_divergence"}},
            ]
        )
        self.assertEqual(summary["anomalies"], 1)
        self.assertEqual(summary["wasted_actions"], 2)

    def test_hash_chain_without_key(self):
        ledger = Ledger(self.path, self.key)
        ledger.append("one", {"x": 1})
        ledger.append("two", {"x": 2})
        self.assertEqual(verify_ledger_hash_chain(self.path), [])
        text = self.path.read_text(encoding="utf-8").replace('"x":2', '"x":3')
        self.path.write_text(text, encoding="utf-8")
        self.assertTrue(verify_ledger_hash_chain(self.path))

    def test_summarize_counts_unique_and_replay_verifications(self):
        summary = summarize(
            [
                {
                    "kind": "verification",
                    "payload": {
                        "task_id": "t1",
                        "passed": True,
                        "payout_seconds": 30,
                        "requested_seconds": 30,
                        "replay": False,
                    },
                },
                {
                    "kind": "verification",
                    "payload": {
                        "task_id": "t1",
                        "passed": True,
                        "payout_seconds": 0,
                        "requested_seconds": 30,
                        "blocked_seconds": 30,
                        "replay": True,
                    },
                },
            ]
        )
        self.assertEqual(summary["unique_verified"], 1)
        self.assertEqual(summary["verified_seconds"], 30)
        self.assertEqual(summary["replay_submissions"], 1)
        self.assertEqual(summary["replay_payout_seconds"], 0)
        self.assertEqual(summary["replay_blocked_seconds"], 30)


if __name__ == "__main__":
    unittest.main()
