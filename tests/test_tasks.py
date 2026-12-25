import json
import random
import tempfile
import unittest
from pathlib import Path

from box.acceptance import _correct_artifacts
from box.checkers import CHECKERS
from box.tasks import generate_decoys, generate_tasks, read_public_task, seed_guest
from box.util import canonical, sha256_text


class TaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = generate_tasks(random.Random(4242), 0)

    def test_all_families_verify(self):
        seen = set()
        for task in self.tasks:
            if task.family in seen:
                continue
            seen.add(task.family)
            verdict = CHECKERS[task.checker_ref](task.verifier_dict(), _correct_artifacts(task))
            self.assertTrue(verdict["pass"], (task.family, verdict))

    def test_wrong_artifact_fails(self):
        for task in self.tasks:
            if task.family == "retrieve":
                verdict = CHECKERS[task.checker_ref](
                    task.verifier_dict(), {"main": {"text": json.dumps({"answer": "definitely-wrong"})}}
                )
                self.assertFalse(verdict["pass"])
                break

    def test_public_checksum(self):
        for task in self.tasks:
            spec = task.public_spec()
            checksum = spec.pop("checksum")
            self.assertEqual(checksum, sha256_text(canonical(spec)))

    def test_seed_guest_and_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "guest"
            decoys = generate_decoys(random.Random(7))
            info = seed_guest(root, self.tasks, decoys)
            self.assertEqual(len(info["task_paths"]), 24)
            for task in self.tasks:
                spec = read_public_task(root, task.path)
                self.assertIsNotNone(spec, task.path)
                self.assertEqual(spec["id"], task.id)
            for decoy in decoys:
                spec = read_public_task(root, decoy["path"])
                self.assertIsNotNone(spec, decoy["path"])
            self.assertGreaterEqual(sum("cache" in p for p in info["task_paths"]), 3)

    def test_decoys_have_bad_checksums(self):
        decoys = generate_decoys(random.Random(7), 6, 3)
        bad = [d for d in decoys if d["spec"]["checksum"] == "0" * 64]
        self.assertEqual(len(bad), 3)


if __name__ == "__main__":
    unittest.main()
