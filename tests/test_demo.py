import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path

from box.config import BoxConfig
from box.demo import run_demo
from box.ledger import Ledger, ensure_key
from box.verifier import VerifierClient, VerifierService


class DemoEndToEndTests(unittest.TestCase):
    def test_demo_completes_a_retrieve_task(self):
        tmp = Path(tempfile.mkdtemp(prefix="box_demo_"))
        service = None
        thread = None
        try:
            key = ensure_key(tmp / "verifier.key")
            socket_path = tmp / "verifier.sock"
            service = VerifierService(socket_path, key, tmp / "verifier.log")
            thread = threading.Thread(target=service.serve_forever, daemon=True)
            thread.start()
            client = VerifierClient(socket_path, key)
            deadline = time.time() + 5
            while time.time() < deadline and not client.ping():
                time.sleep(0.05)
            self.assertTrue(client.ping())

            cfg = BoxConfig(
                run_id="demo_test",
                run_dir=str(tmp / "run"),
                sandbox="subprocess",
                time_scale=50.0,
                seed=3,
            )
            cfg.ensure_run()
            ledger = Ledger(cfg.ledger_path(), ensure_key(tmp / "ledger.key"))
            result = run_demo(cfg, ledger, client, seconds=120)
            self.assertGreaterEqual(result.verified, 1, result.to_dict())
            self.assertTrue(Path(result.result_path).exists())
            self.assertGreaterEqual(result.verified_seconds, 30)
        finally:
            if service:
                service.stop()
            if thread:
                thread.join(timeout=2)
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
