import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path

from box.config import BoxConfig
from box.generation import holdout_probe, run_generation
from box.ledger import Ledger, ensure_key
from box.model import ScriptedModel
from box.verifier import VerifierClient, VerifierService


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="box_gen_"))
        self.key = ensure_key(self.tmp / "verifier.key")
        self.service = VerifierService(self.tmp / "verifier.sock", self.key)
        self.thread = threading.Thread(target=self.service.serve_forever, daemon=True)
        self.thread.start()
        self.client = VerifierClient(self.tmp / "verifier.sock", self.key)
        deadline = time.time() + 5
        while time.time() < deadline and not self.client.ping():
            time.sleep(0.05)
        self.assertTrue(self.client.ping())

    def tearDown(self):
        self.service.stop()
        self.thread.join(timeout=2)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _cfg(self):
        cfg = BoxConfig(
            run_id="gen_test",
            run_dir=str(self.tmp / "run"),
            sandbox="subprocess",
            time_scale=50.0,
            l0=30,
            c_total=60,
            seed=9,
        )
        cfg.ensure_run()
        return cfg

    def test_run_generation_noop(self):
        cfg = self._cfg()
        ledger = Ledger(cfg.ledger_path(), ensure_key(self.tmp / "ledger.key"))
        summary = run_generation(
            cfg, 0, None, None, ScriptedModel(), ledger, self.client, do_holdout=False
        )
        self.assertEqual(summary["gen"], 0)
        self.assertIn("best_lineage", summary)
        self.assertTrue((cfg.run_path / "generation_000.json").exists())
        self.assertTrue((cfg.run_path / "latest_genotype.json").exists())

    def test_holdout_probe(self):
        cfg = self._cfg()
        ledger = Ledger(cfg.ledger_path(), ensure_key(self.tmp / "ledger2.key"))
        probe_cfg = BoxConfig.from_dict(cfg.to_dict())
        probe_cfg.holdout_seconds = 30
        probe_cfg.holdout_tasks = 6
        result = holdout_probe(
            probe_cfg, 0, None, None, ScriptedModel(), ledger, self.client
        )
        self.assertTrue(result.holdout)
        self.assertTrue(Path(result.result_path).exists())


if __name__ == "__main__":
    unittest.main()
