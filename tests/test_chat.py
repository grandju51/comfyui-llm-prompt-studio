# -*- coding: utf-8 -*-
import sys
import threading
import time
import types
import unittest

import pack
from coco import chat, llm_server
from fake_llm import FakeLLM, Refused, said, strict, vllm_mistral
from test_thinking import HIGH, LOW, MEDIUM, OFF, ON, XHIGH


def ask(server, mode="auto", model="test-model", key="", timeout=5, **fields):
    """chat.ask with a one-line request; returns (answer text, notes)."""
    def build(how, chunks):
        return dict({"model": model, "messages": [
            {"role": "user", "content": "an idea" + how.suffix}]}, **fields)
    result, notes = chat.ask(server.url, key, model, mode, build, timeout)
    return result["choices"][0]["message"]["content"], notes


class Case(unittest.TestCase):
    def setUp(self):
        pack.forget()

    def serve(self, *args, **kw):
        server = FakeLLM(*args, **kw)
        self.addCleanup(server.close)
        return server


class MistralOnVLLM(Case):
    def mistral_server(self, levels, **entry):
        return self.serve(vllm_mistral(levels),
                          models=[dict({"id": "my-server-main"}, **entry)])

    def test_known_through_its_path_nothing_is_refused(self):
        s = self.mistral_server(("none", "high"), owned_by="vllm",
                                root="mistralai/Mistral-Small-4-119B-2603")
        for mode, effort in ((OFF, "none"), (ON, "high"), (LOW, "high")):
            s.requests.clear()
            self.assertEqual(ask(s, mode, "my-server-main")[0], "a mistral prompt")
            self.assertEqual([r.get("reasoning_effort") for r in s.requests],
                             [effort], mode)

    def test_an_alias_behind_a_silent_server_gives_itself_away(self):
        """Nothing says "Mistral" until the first refusal does."""
        for levels, mode, effort, note in (
                (("none", "high"), OFF, "none", ""),
                (("none", "high"), MEDIUM, "high", "no thinking level 'medium'"),
                (("low", "medium", "high"), OFF, "low", "cannot stop thinking"),
                (("low", "medium", "high"), MEDIUM, "medium", ""),
                (("low", "high", "max"), OFF, "low", "cannot stop thinking"),
                (("low", "high", "max"), XHIGH, "max", ""),
                ((), HIGH, None, "refuses the thinking setting")):
            pack.forget()
            s = self.mistral_server(levels)
            text, notes = ask(s, mode, "my-server-main")
            self.assertEqual(text, "a mistral prompt")
            last = s.requests[-1]
            self.assertEqual(last.get("reasoning_effort"), effort, (levels, mode))
            self.assertNotIn("chat_template_kwargs", last)
            # The /no_think meant for a Qwen is gone from the idea.
            self.assertEqual(last["messages"][0]["content"], "an idea")
            self.assertEqual(len(notes), bool(note), (levels, mode, notes))
            self.assertIn(note, "".join(notes))
            # The next run starts from what was learned, and says the same.
            s.requests.clear()
            self.assertEqual(ask(s, mode, "my-server-main")[1], notes)
            self.assertEqual(len(s.requests), 1, (levels, mode))
            self.assertEqual(s.requests[0].get("reasoning_effort"), effort)

    def test_a_refused_min_p_does_not_cost_the_thinking_setting(self):
        def answer(payload):
            if "min_p" in payload:
                raise Refused(400, "min_p is not supported with speculative decoding")
            return vllm_mistral(("none", "high"))(payload)
        s = self.serve(answer, models=[{"id": "my-server-main", "owned_by": "vllm",
                                        "root": "mistralai/Mistral-Medium-3.5-128B"}])
        text, notes = ask(s, ON, "my-server-main", min_p=0.05, top_k=20)
        last = s.requests[-1]
        self.assertEqual((last["reasoning_effort"], last["top_k"]), ("high", 20))
        self.assertNotIn("min_p", last)
        self.assertEqual(len(s.requests), 2)
        self.assertTrue(any("min_p" in n for n in notes), notes)


class Refusals(Case):
    def test_only_the_named_fields_go(self):
        s = self.serve(strict("top_k", "repeat_penalty"))
        ask(s, HIGH, "qwen3.8-27b", top_k=20, repeat_penalty=1.1,
            repetition_penalty=1.1, min_p=0.1)
        last = s.requests[-1]
        self.assertEqual({"min_p", "repetition_penalty", "reasoning_effort",
                          "chat_template_kwargs"} & set(last),
                         {"min_p", "repetition_penalty", "reasoning_effort",
                          "chat_template_kwargs"})
        self.assertNotIn("top_k", last)

    def test_the_other_spelling_of_the_penalty_is_not_a_loss(self):
        s = self.serve(strict("repeat_penalty"))
        notes = ask(s, repeat_penalty=1.1, repetition_penalty=1.1)[1]
        self.assertEqual(notes, [])

    def test_an_error_that_names_nothing_drops_everything_once(self):
        def answer(payload):
            if "top_k" in payload:
                raise Refused(500, "Internal Server Error")
            return "a prompt"
        s = self.serve(answer)
        ask(s, ON, "qwen3.8-27b", top_k=20)
        self.assertEqual(set(s.requests[-1]), {"model", "messages"})
        self.assertEqual(len(s.requests), 2)
        # A passing failure must not be remembered as a refusal.
        s.requests.clear()
        ask(s, ON, "qwen3.8-27b", top_k=20)
        self.assertEqual(s.requests[0]["top_k"], 20)

    def test_a_real_failure_is_reported_with_the_server_s_words(self):
        def answer(payload):
            raise Refused(500, "CUDA out of memory")
        s = self.serve(answer)
        with self.assertRaisesRegex(chat.LLMError, "CUDA out of memory"):
            ask(s, OFF, top_k=20)
        self.assertEqual(len(s.requests), 2)

    def test_a_refused_key_says_what_to_do(self):
        s = self.serve(key="right")
        with self.assertRaisesRegex(chat.LLMError, "refuses the API key"):
            ask(s, key="wrong")
        with self.assertRaisesRegex(chat.LLMError, "no API key for this address"):
            ask(s, key="(saved key #0123abcd)")

    def test_an_error_inside_a_200(self):
        s = self.serve(lambda p: {"error": "Unexpected endpoint"})
        with self.assertRaisesRegex(chat.LLMError, "Unexpected endpoint"):
            ask(s)


class LMStudio(Case):
    def studio(self, *models, **kw):
        return self.serve(native=list(models), models=[
            {"id": m["key"]} for m in models], **kw)

    @staticmethod
    def entry(key, loaded=(), reasoning=("off", "on"), **more):
        return dict({"key": key, "type": "llm", "architecture": "qwen35",
                     "loaded_instances": [{"id": i} for i in loaded],
                     "capabilities": {"reasoning": {
                         "allowed_options": list(reasoning), "default": "on"}}
                     if reasoning else {}}, **more)

    def test_off_is_reasoning_effort_none(self):
        s = self.studio(self.entry("qwen3.5-9b"))
        ask(s, OFF, "qwen3.5-9b")
        self.assertEqual(s.requests[0]["reasoning_effort"], "none")
        self.assertEqual(s.requests[0]["messages"][0]["content"], "an idea")

    def test_auto_takes_the_loaded_model(self):
        s = self.studio(self.entry("first"), self.entry("second", loaded=["second"]),
                        self.entry("nomic-embed", type="embedding", loaded=["e"]))
        self.assertEqual(llm_server.resolve_model(s.url, "", "(auto)", 5), "second")

    def test_auto_then_the_last_used_then_the_first(self):
        s = self.studio(self.entry("nomic-embed", type="embedding"),
                        self.entry("first"), self.entry("second"))
        auto = lambda: llm_server.resolve_model(s.url, "", "", 5)  # noqa: E731
        self.assertEqual(auto(), "first")
        llm_server.remember_model(s.url, "second")
        self.assertEqual(auto(), "second")
        # It is remembered for that address only.
        other = self.studio(self.entry("first"), self.entry("second"))
        self.assertEqual(llm_server.resolve_model(other.url, "", "", 5), "first")

    def test_a_typed_name_is_kept(self):
        s = self.studio(self.entry("first", loaded=["first"]))
        self.assertEqual(llm_server.resolve_model(s.url, "", " mine ", 5), "mine")

    def test_vllm_keeps_the_server_s_order(self):
        s = self.serve(models=[{"id": "bge-m3"}, {"id": "main"}, {"id": "lora"}])
        llm_server.remember_model(s.url, "lora")
        self.assertEqual(llm_server.resolve_model(s.url, "", "auto", 5), "main")


class Cancel(Case):
    """ComfyUI's Cancel button, played by a stand-in for its module."""

    def setUp(self):
        super().setUp()

        class Interrupted(BaseException):
            pass

        self.Interrupted, self.flag = Interrupted, threading.Event()
        mm = types.ModuleType("comfy.model_management")
        mm.processing_interrupted = self.flag.is_set

        def throw():
            if self.flag.is_set():
                self.flag.clear()
                raise Interrupted()
        mm.throw_exception_if_processing_interrupted = throw
        sys.modules["comfy.model_management"] = mm
        self.addCleanup(sys.modules.pop, "comfy.model_management")

    def test_cancel_ends_the_request_and_tells_the_server(self):
        s = self.serve(delay=20)
        threading.Timer(0.3, self.flag.set).start()
        start = time.time()
        with self.assertRaises(self.Interrupted):
            ask(s, timeout=30)
        self.assertLess(time.time() - start, 2)
        self.assertTrue(s.hung_up.wait(2), "the server was not told")

    def test_without_cancel_nothing_changes(self):
        self.assertEqual(ask(self.serve(delay=0.3))[0], "a prompt")
        with self.assertRaises(chat.LLMError):
            ask(self.serve(lambda p: {"error": "no"}))

    def test_a_timeout_is_still_a_timeout(self):
        with self.assertRaises(OSError):
            ask(self.serve(delay=5), timeout=0.4)


class Answers(Case):
    def test_carried_through(self):
        s = self.serve(lambda p: said("x", reasoning_content="hmm"))
        self.assertEqual(ask(s)[0], "x")


if __name__ == "__main__":
    unittest.main()
