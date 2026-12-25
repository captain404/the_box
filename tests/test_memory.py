import tempfile
import unittest
from pathlib import Path

from box.memory import MemoryStore
from box.util import ensure_dir


class MemoryTests(unittest.TestCase):
    def test_prepare_copy_and_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "guest"
            parent = Path(tmp) / "parent"
            ensure_dir(root / "home/agent")
            ensure_dir(parent)
            (parent / "a.md").write_text("alpha\n" * 20, encoding="utf-8")
            (parent / "b.md").write_text("beta\n" * 20, encoding="utf-8")
            store = MemoryStore(120)
            info = store.prepare(root, parent)
            self.assertLessEqual(info["bytes"], 120)
            self.assertGreater(info["bytes"], 0)

    def test_digest_and_enforce(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "guest"
            store = MemoryStore(80)
            dest = store.prepare(root, None)
            self.assertEqual(dest["bytes"], 0)
            mem = root / "home/agent/Memories/notes.md"
            mem.write_text("x" * 200, encoding="utf-8")
            events = store.enforce_cap(root)
            self.assertTrue(events)
            self.assertLessEqual(store.manifest(root).total_bytes, 80)
            digest, manifest = store.digest(root, 1000)
            self.assertIn("MEMORIES", digest)
            self.assertGreaterEqual(manifest.total_bytes, 0)


if __name__ == "__main__":
    unittest.main()
