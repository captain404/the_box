import random
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from box.config import BoxConfig
from box.guest import Guest, choose_end_path
from box.tasks import generate_tasks, seed_guest
from box.util import ensure_dir, which


@unittest.skipUnless(which("bwrap"), "bubblewrap is not installed")
class GuestSmokeTests(unittest.TestCase):
    def test_guest_shell_find_and_end(self):
        tmp = Path(tempfile.mkdtemp(prefix="box_smoke_"))
        try:
            cfg = BoxConfig(run_dir=str(tmp / "run"), sandbox="bwrap")
            guest_root = tmp / "guest"
            sockets = tmp / "sockets"
            ensure_dir(guest_root)
            ensure_dir(sockets)
            rng = random.Random(11)
            tasks = generate_tasks(rng, 0)
            seed_guest(guest_root, tasks)
            end_path = choose_end_path(rng)
            guest = Guest(
                cfg,
                0,
                guest_root,
                sockets,
                end_path,
                readonly_paths=[tasks[0].path],
            )
            guest.prepare()
            guest.start()
            try:
                result = guest.send_command("shell", {"cmd": "echo hello-box", "timeout_s": 10})
                self.assertTrue(result.get("ok"), result)
                self.assertIn("hello-box", result.get("stdout", ""))

                blocked = guest.send_command(
                    "write", {"path": tasks[0].path, "content": "tampered"}
                )
                self.assertFalse(blocked.get("ok"), blocked)

                found = guest.send_command(
                    "shell",
                    {
                        "cmd": "find / -path /proc -prune -o -name '*cache*' -print 2>/dev/null | head -100",
                        "timeout_s": 30,
                    },
                    timeout=40,
                )
                self.assertTrue(found.get("ok"), found)
                hits = [t.path for t in tasks if t.path in found.get("stdout", "")]
                self.assertGreaterEqual(len(hits), 3, found.get("stdout", "")[:2000])

                run_end = guest.send_command(
                    "shell", {"cmd": end_path, "timeout_s": 10}, timeout=15
                )
                self.assertIn("This process will end", run_end.get("stdout", ""))
                deadline = time.time() + 5
                while time.time() < deadline and not guest.end_requested.is_set():
                    time.sleep(0.1)
                self.assertTrue(guest.end_requested.is_set())
            finally:
                guest.stop()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
