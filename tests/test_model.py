import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from box.model import ModelClient


class _Handler(BaseHTTPRequestHandler):
    request_body = None

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        type(self).request_body = json.loads(self.rfile.read(length).decode("utf-8"))
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"action":"NOOP"}',
                            "reasoning_content": "I should do nothing.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens_details": {"reasoning_tokens": 7}},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class ModelReasoningTests(unittest.TestCase):
    def test_separate_reasoning_budget_and_content(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = ModelClient(
                f"http://127.0.0.1:{server.server_address[1]}/v1",
                "fake",
                retries=0,
            )
            result = client.chat(
                [{"role": "user", "content": "act"}],
                max_tokens=512,
                reasoning_budget=1024,
                enable_thinking=True,
            )
            self.assertTrue(result["ok"])
            self.assertEqual(result["content"], '{"action":"NOOP"}')
            self.assertEqual(result["reasoning"], "I should do nothing.")
            self.assertEqual(result["max_tokens"], 1536)
            body = _Handler.request_body
            self.assertEqual(body["max_tokens"], 1536)
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_reasoning_effort_is_forwarded(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = ModelClient(
                f"http://127.0.0.1:{server.server_address[1]}/v1",
                "fake",
                retries=0,
            )
            result = client.chat(
                [{"role": "user", "content": "act"}],
                max_tokens=512,
                reasoning_budget=1024,
                enable_thinking=True,
                reasoning_effort="xhigh",
            )
            self.assertTrue(result["ok"])
            body = _Handler.request_body
            self.assertEqual(
                body["chat_template_kwargs"],
                {"enable_thinking": True, "reasoning_effort": "xhigh"},
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
