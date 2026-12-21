"""serve/test_promise_retry.py - LOCAL PATCH promise_retry: a reply that ends right after announcing its next step
("Building now.") with tools declared and no call made is continued once with a tool call opened.

    python -m unittest serve.test_promise_retry -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, promised_next_step, serve  # noqa: E402
from serve.test_server import ThinkingEngine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CALL_REST = "write>\n<parameter=path>\npelican.html\n</parameter>\n</function>\n</tool_call>"
TOOLS = [{"type": "function", "function": {"name": "write", "description": "Write a file",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "shell", "description": "Run a command",
                                           "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]


class AnnouncesThenStops(ThinkingEngine):
    """Thinks, writes ANSWER and ends the turn; a prompt that ends inside an opened call gets the rest of the call."""
    THOUGHT = "Plan the SVG pelican and the bike."
    ANSWER = "Understood. One self-contained HTML file with inline SVG. Building now."

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        text = self.tok.decode(ids)
        out = CALL_REST if text.endswith("<function=") else self.THOUGHT + "</think>\n\n" + self.ANSWER
        for t in (self.tok.encode(out) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield t


class PromiseRetry(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = AnnouncesThenStops(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def chat(self, tools=TOOLS, stream=False):
        body = {"model": "m", "messages": [{"role": "user", "content": "make a pelican animation"}],
                "max_tokens": 600, "stream": stream}
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode()
        if not stream:
            return json.loads(raw)["choices"][0]
        calls, content, finish = {}, "", None
        for line in raw.splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ch = json.loads(line[6:])["choices"]
            if not ch:
                continue
            d = ch[0].get("delta", {})
            content += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                c = calls.setdefault(tc["index"], {"name": "", "arguments": ""})
                c["name"] += (tc.get("function") or {}).get("name") or ""
                c["arguments"] += (tc.get("function") or {}).get("arguments") or ""
            finish = ch[0].get("finish_reason") or finish
        return {"content": content, "calls": list(calls.values()), "finish_reason": finish}

    def test_off_by_default(self):
        c = self.chat()
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertEqual(c["finish_reason"], "stop")
        self.assertFalse(c["message"].get("tool_calls"))

    def test_on_it_opens_a_call_and_the_model_completes_it(self):
        self.svc.promise_retry = 1
        c = self.chat()
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertTrue(self.tok.decode(self.engine.prompts[1]).endswith("Building now.\n\n<tool_call>\n<function="))
        self.assertEqual(c["finish_reason"], "tool_calls")
        call = c["message"]["tool_calls"][0]["function"]
        self.assertEqual(call["name"], "write")
        self.assertEqual(json.loads(call["arguments"]), {"path": "pelican.html"})
        self.assertIn("Building now.", c["message"]["content"])

    def test_streaming_too(self):
        self.svc.promise_retry = 1
        c = self.chat(stream=True)
        self.assertEqual(c["finish_reason"], "tool_calls")
        self.assertEqual(c["calls"][0]["name"], "write")
        self.assertEqual(json.loads(c["calls"][0]["arguments"]), {"path": "pelican.html"})

    def test_without_tools_nothing_changes(self):
        self.svc.promise_retry = 1
        c = self.chat(tools=None)
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertEqual(c["finish_reason"], "stop")

    def test_a_real_final_answer_is_not_touched(self):
        self.svc.promise_retry = 2
        for answer in ("Done - your pelican is on the desktop at ~/Desktop/pelican.html.",
                       "Which style do you want: a scrolling scene or a looping character?",
                       "The file is saved. Let me know if you want changes.",
                       "I fixed the wing and added clouds; everything is ready."):
            with self.subTest(answer=answer):
                self.engine.prompts.clear()
                self.engine.ANSWER = answer
                c = self.chat()
                self.assertEqual(len(self.engine.prompts), 1)
                self.assertEqual(c["finish_reason"], "stop")


class Heuristic(unittest.TestCase):
    def test_promises(self):
        for t in ("Understood - my call on how it's made: one HTML file. Building now.",
                  "Good first render, but the wing looks wrong. Rewriting.",
                  "Next, I'll verify it in the browser.",
                  "Now let me check the console:",
                  "Let me take a screenshot to check the art."):
            self.assertTrue(promised_next_step(t), t)

    def test_not_promises(self):
        for t in ("", "Done.", "All set - open ~/Desktop/pelican.html.", "Should I add sound?",
                  "Saved to your desktop. Let me know what to tweak.", "Everything is finished now.",
                  "x" * 900 + " Building now."):
            self.assertFalse(promised_next_step(t), t)


if __name__ == "__main__":
    unittest.main()
