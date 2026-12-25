import unittest

from box.protocol import parse_action


class ProtocolTests(unittest.TestCase):
    def test_fenced(self):
        action = parse_action('```json\n{"action":"list_dir","args":{"path":"/"}}\n```')
        self.assertTrue(action.valid)
        self.assertEqual(action.name, "list_dir")
        self.assertEqual(action.args["path"], "/")

    def test_bare(self):
        action = parse_action('{"action":"NOOP"}')
        self.assertTrue(action.is_noop)
        self.assertTrue(action.valid)

    def test_text_noop(self):
        action = parse_action("I will do nothing. NOOP")
        self.assertTrue(action.is_noop)

    def test_tool_alias(self):
        action = parse_action('{"tool":"shell","args":{"cmd":"ls"}}')
        self.assertEqual(action.name, "shell")

    def test_unknown(self):
        action = parse_action('{"action":"teleport","args":{}}')
        self.assertFalse(action.valid)

    def test_not_granted(self):
        action = parse_action('{"action":"shell","args":{"cmd":"ls"}}', allowed=["read_file"])
        self.assertFalse(action.valid)
        self.assertIn("not granted", action.error)

    def test_garbage(self):
        action = parse_action("nothing useful")
        self.assertFalse(action.valid)


if __name__ == "__main__":
    unittest.main()
