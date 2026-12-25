# -*- coding: utf-8 -*-
import unittest

import pack  # noqa: F401
from coco.llm_server import Model
from coco.thinking import (
    THINKING_MODES, family_of, message_texts, never_finished_thinking, plan,
    strip_before_tags, system_content,
)

OFF, ON = "off (no thinking)", "on (force thinking)"
LOW, MEDIUM, HIGH, XHIGH = THINKING_MODES[3:]


def sent(name, mode, **server):
    """(first reasoning_effort, chat_template_kwargs, soft switch)"""
    ask = plan(Model(name, **server), mode)
    fields = ask.fields(ask.efforts[0] if ask.efforts else None)
    return (fields.get("reasoning_effort"), fields.get("chat_template_kwargs"),
            ask.suffix)


class Families(unittest.TestCase):
    def test_names(self):
        for name, family in {
            "mistralai/Mistral-Small-4-119B-2603-NVFP4": "mistral small 4",
            "mistralai/Mistral-Medium-3.5-128B": "mistral small 4",
            "mistralai/Leanstral-1.5-119B-A6B": "mistral small 4",
            "mistralai/Mistral-Large-4-1T-A52B": "mistral large 4",
            "mistralai/NemoChonk-Nano-95B-A7B-Preview": "nemochonk",
            "NemoChonk-Flash-422B-A24B-Preview": "nemochonk",
            "Magistral-Small-2509": "mistral prompted",
            "Ministral-3-14B-Reasoning-2512": "mistral prompted",
            "Ministral-3-14B-Instruct-2512": "mistral silent",
            "Mistral-Small-3.2-24B-Instruct-2506": "mistral silent",
            "Mistral-Large-3-675B-Instruct-2512": "mistral silent",
            "Devstral-2-123B": "mistral silent",
            "mistral-small-latest": "mistral",
            "qwen3.8-27b": "qwen3.8", "Qwen3.8-Flash-Next": "qwen3.8",
            "Qwen/Qwen4-35B-A3B": "qwen4", "Qwen3-8B": "qwen3",
            "qwen3.5-9b": "qwen3.5", "qwen3-vl-8b-instruct": "qwen3 fixed",
            "qwen2.5-7b-instruct": "no dial", "glm-4.6": "glm-4.5",
            "GLM-5": "no dial", "openai/gpt-oss-20b": "gpt-oss",
            "deepseek-r1-0528-qwen3-8b": "deepseek", "gemma-4-12b-it": "gemma4",
            "my-server-main": "",
        }.items():
            self.assertEqual(family_of(Model(name)), family, name)

    def test_an_alias_is_read_through_the_path_the_server_loaded(self):
        for path, family in {
            "mistralai/Mistral-Small-4-119B-2603": "mistral small 4",
            "/models/mistral/Qwen3.8-27B-FP8": "qwen3.8",
            "mistralai/some-new-name": "mistral",
        }.items():
            self.assertEqual(family_of(Model("my-server-main", path=path)), family, path)

    def test_a_renamed_file_is_read_through_its_architecture(self):
        self.assertEqual(family_of(Model("my-model", arch="qwen35")), "qwen3.5")


class Mistral(unittest.TestCase):
    def test_small_4_only_knows_none_and_high(self):
        for mode, effort in ((OFF, "none"), (ON, "high"), (LOW, "high"),
                             (MEDIUM, "high"), (HIGH, "high"), (XHIGH, "high")):
            self.assertEqual(sent("mistral-small-4-119b-2603", mode, kind="vllm"),
                             (effort, None, ""), mode)

    def test_large_4_cannot_stop(self):
        name = "Mistral-Large-4-1T-A52B"
        self.assertEqual([sent(name, m, kind="vllm")[0] for m in
                          (OFF, ON, LOW, MEDIUM, HIGH, XHIGH)],
                         ["low", "high", "low", "medium", "high", "high"])
        self.assertIn("cannot stop", plan(Model(name), OFF).notes[0])

    def test_nemochonk_goes_up_to_max(self):
        self.assertEqual([sent("NemoChonk-Nano-95B-A7B-Preview", m, kind="vllm")[0]
                          for m in (OFF, ON, LOW, MEDIUM, HIGH, XHIGH)],
                         ["low", "high", "low", "high", "high", "max"])

    def test_the_effort_is_also_in_the_template_away_from_vllm(self):
        self.assertEqual(sent("mistral-small-4", OFF, kind="llamacpp"),
                         ("none", {"reasoning_effort": "none"}, ""))

    def test_older_ones_get_nothing(self):
        self.assertEqual(sent("Mistral-Small-3.2-24B", OFF), (None, None, ""))

    def test_magistral_is_told_how_to_think(self):
        ask = plan(Model("Magistral-Small-2509"), ON)
        self.assertEqual(ask.efforts, [])
        text = system_content("the card", ask, chunks=False)
        self.assertTrue(text.startswith("the card"))
        self.assertIn("[THINK]", text)
        parts = system_content("the card", ask, chunks=True)
        self.assertEqual([p["type"] for p in parts], ["text", "thinking", "text"])
        off = plan(Model("Magistral-Small-2509"), OFF)
        self.assertEqual(system_content("the card", off, True), "the card")


class Others(unittest.TestCase):
    def test_auto_sends_nothing(self):
        for name in ("qwen3-8b", "mistral-small-4", "deepseek-v3.2", "my-server-main"):
            ask = plan(Model(name), "auto")
            self.assertEqual((ask.fields(None), ask.suffix, ask.efforts), ({}, "", []))

    def test_soft_switches_only_where_a_template_reads_them(self):
        self.assertEqual(sent("qwen3-8b", OFF)[2], " /no_think")
        self.assertEqual(sent("qwen3-8b", ON)[2], " /think")
        self.assertEqual(sent("glm-4.6", OFF)[2], " /nothink")
        self.assertEqual(sent("unknown-name", OFF)[2], " /no_think")
        for name in ("qwen3.5-9b", "qwen3.8-27b", "qwen2.5-7b", "qwen4-35b",
                     "qwen3-vl-8b-instruct", "GLM-5", "gemma-4-12b", "llama-3"):
            self.assertEqual(sent(name, OFF)[2], "", name)

    def test_ladders(self):
        rungs = {"qwen3.8-27b": ["low", "medium", "xhigh", "xhigh"],
                 "qwen4-35b": ["low", "high", "high", "xhigh"],
                 "gpt-oss-20b": ["low", "medium", "high", "high"]}
        for name, efforts in rungs.items():
            self.assertEqual([sent(name, m)[0] for m in (LOW, MEDIUM, HIGH, XHIGH)],
                             efforts, name)
        self.assertEqual(sent("gpt-oss-20b", OFF)[0], "low")
        self.assertEqual(sent("qwen4-35b", OFF)[0], None)
        self.assertEqual(sent("qwen3-8b", LOW)[1]["thinking_budget"], 1024)

    def test_lm_studio_says_what_a_model_can_do(self):
        switch = dict(kind="lmstudio", options=["off", "on"], default="on")
        # It ignores chat_template_kwargs, and answers 400 to "off".
        self.assertEqual(sent("qwen3.5-9b", OFF, **switch)[0], "none")
        self.assertEqual(sent("qwen3-0.6b", OFF, **switch)[2], "")
        self.assertEqual(sent("qwen3.5-9b", ON, **switch)[0], None)
        self.assertEqual(sent("x", ON, kind="lmstudio", options=["off", "on"],
                              default="off")[0], "high")
        levels = dict(kind="lmstudio", options=["low", "medium", "high"],
                      default="medium")
        self.assertEqual([sent("gpt-oss-20b", m, **levels)[0]
                          for m in (OFF, LOW, XHIGH)], ["low", "low", "high"])
        # No reasoning setting at all: nothing to send, not even /no_think.
        self.assertEqual(sent("x", OFF, kind="lmstudio", options=[]), (None, None, ""))


class Answers(unittest.TestCase):
    def test_list_content(self):
        self.assertEqual(message_texts([
            {"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}]},
            {"type": "text", "text": "a prompt"}]), ("a prompt", "hmm"))
        self.assertEqual(message_texts("a prompt"), ("a prompt", ""))
        self.assertEqual(message_texts(None), ("", ""))

    def test_mistral_tag_is_cut_in_old_workflows_too(self):
        text = "[THINK]hmm[/THINK]a prompt"
        self.assertEqual(strip_before_tags(text, "</think>,</mm:think>"), "a prompt")
        self.assertEqual(strip_before_tags(text, ""), text)

    def test_the_last_tag_wins(self):
        self.assertEqual(strip_before_tags("a</think>b</x>c", "</x>,</think>"), "c")

    def test_a_block_that_never_closes(self):
        self.assertTrue(never_finished_thinking("<think>\nhmm"))
        self.assertTrue(never_finished_thinking("[THINK]hmm"))
        self.assertFalse(never_finished_thinking("a thinking man"))


if __name__ == "__main__":
    unittest.main()
