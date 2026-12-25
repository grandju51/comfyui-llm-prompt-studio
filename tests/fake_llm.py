# -*- coding: utf-8 -*-
"""A small LLM server that refuses what the real ones refuse."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def said(text, **more):
    """A completion holding ``text``."""
    message = dict({"role": "assistant", "content": text}, **more)
    return {"choices": [{"message": message, "finish_reason": "stop"}]}


class Refused(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


class FakeLLM:
    """``answer(payload)`` returns a completion or a text, or raises Refused.

    ``models``   entries of /v1/models
    ``native``   entries of LM Studio's /api/v1/models; None = 404, not LM Studio
    ``delay``    seconds before a completion is sent
    ``requests`` the chat payloads received; ``keys`` their Authorization
    ``hung_up``  set when a client left before its answer
    """

    def __init__(self, answer=lambda payload: "a prompt", models=None, native=None,
                 delay=0.0, key=None):
        self.answer, self.native, self.delay, self.key = answer, native, delay, key
        self.models = models or [{"id": "test-model"}]
        self.requests, self.keys, self.paths = [], [], []
        self.hung_up = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, code, data):
                body = json.dumps(data).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def allowed(self):
                fake.paths.append(self.path)
                sent = self.headers.get("Authorization")
                fake.keys.append(sent)
                if fake.key and sent != "Bearer " + fake.key:
                    self.reply(401, {"error": "invalid or missing API key"})
                    return False
                return True

            def do_GET(self):
                if not self.allowed():
                    return
                if self.path == "/v1/models":
                    self.reply(200, {"object": "list", "data": fake.models})
                elif self.path == "/api/v1/models" and fake.native is not None:
                    self.reply(200, {"models": fake.native})
                else:
                    self.reply(404, {"error": "no such address"})

            def do_POST(self):
                payload = json.loads(self.rfile.read(
                    int(self.headers.get("Content-Length") or 0)))
                if not self.allowed():
                    return
                if self.path != "/v1/chat/completions":
                    return self.reply(404, {"error": "no such address"})
                fake.requests.append(payload)
                until = time.time() + fake.delay
                while time.time() < until:
                    time.sleep(0.02)
                    self.connection.setblocking(False)
                    try:
                        if self.connection.recv(1) == b"":
                            fake.hung_up.set()
                            return
                    except BlockingIOError:
                        pass
                    finally:
                        self.connection.setblocking(True)
                try:
                    out = fake.answer(payload)
                except Refused as e:
                    return self.reply(e.code, {"error": {"message": e.message}})
                self.reply(200, out if isinstance(out, dict) else said(out))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, args=(0.02,),
                         daemon=True).start()
        self.root = "http://127.0.0.1:%d" % self.server.server_port
        self.url = self.root + "/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ------------------------------------------------------- the refusals of vLLM
def vllm_mistral(levels):
    """vLLM serving a Mistral with its own tokenizer; ``levels`` it accepts."""
    def answer(payload):
        if "chat_template_kwargs" in payload or "chat_template" in payload:
            raise Refused(400, "chat_template is not supported for Mistral tokenizers.")
        effort = payload.get("reasoning_effort")
        if effort is not None and effort not in levels:
            raise Refused(400, "reasoning_effort='%s' is not supported for this model"
                          % effort)
        thinks = effort not in (None, "none")
        return said("a mistral prompt", **({"reasoning": "hmm"} if thinks else {}))
    return answer


def strict(*unknown):
    """A server that validates its requests and names the field it dislikes."""
    def answer(payload):
        for field in unknown:
            if field in payload:
                raise Refused(400, "Unknown field: %s" % field)
        return "a prompt"
    return answer
