# -*- coding: utf-8 -*-
import re
import sys
import types
import unittest

import pack
from coco import nodes, store
from coco.nodes import LLMPromptStudio
from fake_llm import FakeLLM, Refused, said


def defaults():
    """The value every widget has on a fresh node."""
    spec, out = LLMPromptStudio.INPUT_TYPES(), {}
    for section in ("required", "optional"):
        for name, (kind, *opts) in spec[section].items():
            opts = opts[0] if opts else {}
            if isinstance(kind, list):
                out[name] = opts.get("default", kind[0])
            elif "default" in opts:
                out[name] = opts["default"]
    return out


class Page:
    """A workflow open in ComfyUI: one coco node, and savers on its outputs."""

    def __init__(self, server, workflow="w1", node="5", **widgets):
        self.wf, self.id = workflow, node
        self.widgets = dict(defaults(), base_url=server.url, model="test-model",
                            thinking="auto", target_model="LTX-2 (LTX 2.3, video)",
                            seed=1)
        self.widgets.update(widgets)
        self.wired, self.off, self.props = {1}, set(), {}

    def slot(self, video):
        return 0 if video == 1 else video + 1

    def graph(self):
        g = {self.id: {"class_type": "LLMPromptStudio", "inputs": dict(self.widgets)}}
        for k in self.wired - self.off:
            g["1%02d" % k] = {"class_type": "SaveText",
                              "inputs": {"text": [self.id, self.slot(k)]}}
        return g

    def png(self):
        names = ["prompt", "raw_response", "story_sheet"] + [
            "prompt_%d" % k for k in range(2, 17)]
        return {"workflow": {"id": self.wf, "nodes": [{
            "id": int(self.id), "type": "LLMPromptStudio",
            "properties": dict(self.props),
            "outputs": [{"name": n, "links": [i] if i in {
                self.slot(k) for k in self.wired} else None}
                for i, n in enumerate(names)]}]}}

    def queue(self):
        """One queue: (value of IS_CHANGED, the prompt outputs by video, ui)."""
        data = store.on_prompt({"prompt": self.graph(), "extra_data": {
            "extra_pnginfo": self.png()}})
        graph, png = data["prompt"], data["extra_data"]["extra_pnginfo"]
        store.running = lambda: (graph, png)
        changed = LLMPromptStudio.IS_CHANGED(unique_id=self.id, seed=self.widgets["seed"])
        out = LLMPromptStudio().generate(prompt=graph, extra_pnginfo=png,
                                         unique_id=self.id, **self.widgets)
        self.saved = png
        ui, res = out["ui"], out["result"]
        if "sequence_sheet" in ui:       # what the page does with it
            self.props = {"cocoSequence": ui["sequence_sheet"][0],
                          "cocoSequencePlan": ui["sequence_plan"][0]}
        return changed, {k: res[self.slot(k)] for k in range(1, 17)
                         if res[self.slot(k)]}, ui


def writer(extra_lines=0):
    """An LLM that plans, then writes; ``extra_lines`` it adds to the plan."""
    def answer(payload):
        system = payload["messages"][0]["content"]
        user = payload["messages"][-1]["content"]
        m = re.search(r"sequence of exactly (\d+) videos", system)
        if m:
            return "[BIBLE]\nAnn, red coat\n[PLAN]\n" + "\n".join(
                "VIDEO %d: scene %d" % (k, k)
                for k in range(1, int(m.group(1)) + 1 + extra_lines))
        k = re.search(r"VIDEO (\d+)", user).group(1)
        answer.count = getattr(answer, "count", 0) + 1
        return "text %s #%d" % (k, answer.count)
    return answer


def asked(server):
    """What each request was for: "plan" or the number of a video."""
    out = []
    for r in server.requests:
        plan = "sequence of exactly" in r["messages"][0]["content"]
        out.append("plan" if plan else int(re.search(
            r"VIDEO (\d+)", r["messages"][-1]["content"]).group(1)))
    server.requests.clear()
    return out


class Case(unittest.TestCase):
    def setUp(self):
        pack.forget()
        real = store.running
        self.addCleanup(setattr, store, "running", real)

    def serve(self, *args, **kw):
        server = FakeLLM(*args, **kw)
        self.addCleanup(server.close)
        return server


class OnePrompt(Case):
    def test_simple(self):
        s = self.serve(lambda p: "<think>hmm</think>\n a prompt")
        page = Page(s)
        changed, out, ui = page.queue()
        self.assertEqual((changed, out), (1, {1: "a prompt"}))
        self.assertEqual(ui["text"], ["a prompt"])
        self.assertEqual(page.saved["coco"]["nodes"]["5"]["prompt"], "a prompt")

    def test_an_error_stops_the_run_and_is_not_remembered(self):
        broken = [True]

        def answer(payload):
            if broken[0]:
                raise Refused(500, "model crashed")
            return "a prompt"
        page = Page(self.serve(answer))
        with self.assertRaisesRegex(RuntimeError, "model crashed"):
            page.queue()
        broken[0] = False
        self.assertEqual(page.queue()[1], {1: "a prompt"})

    def test_thinking_without_an_answer_stops_the_run(self):
        cut = lambda t, **m: {"choices": [{  # noqa: E731
            "message": dict({"content": t}, **m), "finish_reason": "length"}]}
        for answer in (cut("<think>hmm hmm"), cut("[THINK]hmm"), cut(None),
                       cut("", reasoning="hmm")):
            with self.assertRaisesRegex(RuntimeError, "max_tokens"):
                Page(self.serve(lambda p, a=answer: a)).queue()

    def test_a_prompt_cut_short_is_kept_but_said(self):
        s = self.serve(lambda p: {"choices": [{"message": {"content": "a pro"},
                                               "finish_reason": "length"}]})
        _c, out, ui = Page(s).queue()
        self.assertEqual(out, {1: "a pro"})
        self.assertIn("cut at max_tokens", ui["llm_warn"][0])

    def test_raw_response_shows_the_reasoning_kept_apart(self):
        s = self.serve(lambda p: said("a prompt", reasoning="hmm"))
        page = Page(s)
        out = LLMPromptStudio().generate(prompt=page.graph(), unique_id="5",
                                         **page.widgets)
        self.assertEqual(out["result"][0], "a prompt")
        self.assertEqual(out["result"][1], "<think>\nhmm\n</think>\n\na prompt")

    def test_the_negative_line_leaves_the_prompt(self):
        s = self.serve(lambda p: "1girl, frieren (sousou no frieren), (hat:1.2)\n"
                                 "Negative prompt: rain")
        page = Page(s, target_model="Illustrious")
        _c, out, ui = page.queue()
        self.assertEqual(out[1], r"1girl, frieren \(sousou no frieren\), (hat:1.2)")
        self.assertEqual(ui["text"][0].split("\n")[-1], "Negative prompt: rain")
        self.assertEqual(page.saved["coco"]["nodes"]["5"]["negative"], "rain")

    def test_other_cards_keep_their_parentheses(self):
        s = self.serve(lambda p: "a cat (black)")
        self.assertEqual(Page(s).queue()[1], {1: "a cat (black)"})

    def test_llm_off(self):
        s = self.serve()
        out = Page(s, enabled=False, user_prompt="my text (x)",
                   target_model="SDXL").queue()[1]
        self.assertEqual((out, s.requests), ({1: "my text (x)"}, []))

    def test_an_empty_card_means_the_preset(self):
        s = self.serve()
        Page(s, target_model="SDXL", system_prompt="").queue()
        self.assertIn("Stable Diffusion XL", s.requests[0]["messages"][0]["content"])

    def test_old_card_names(self):
        old = "MiniMax H3 / Hailuo 3 (timeline)"
        self.assertIs(LLMPromptStudio.VALIDATE_INPUTS(target_model=old), True)
        self.assertIs(LLMPromptStudio.VALIDATE_INPUTS(target_model=None), True)
        self.assertIn("no card", LLMPromptStudio.VALIDATE_INPUTS(target_model="nope"))
        s = self.serve()
        Page(s, target_model=old, system_prompt="").queue()
        self.assertIn("MiniMax H3", s.requests[0]["messages"][0]["content"])

    def test_memory_of_the_chat_stays_in_its_workflow(self):
        s = self.serve()
        for wf in ("w1", "w1", "w2"):
            Page(s, workflow=wf, keep_history=True).queue()
        self.assertEqual([len(r["messages"]) for r in s.requests], [2, 4, 2])


class Offline(Case):
    def off(self, page):
        page.widgets["base_url"] = "http://127.0.0.1:9/v1"
        return page

    def test_reuses_the_prompt_of_this_workflow_only(self):
        s = self.serve()
        page = Page(s)
        page.queue()
        pack.restart()
        changed, out, ui = self.off(page).queue()
        self.assertEqual(out, {1: "a prompt"})
        self.assertIn("llm_offline", ui)
        # Until the LLM is back, the node runs again whatever the seed.
        self.assertNotEqual(page.queue()[0], page.queue()[0])
        with self.assertRaisesRegex(RuntimeError, "no earlier prompt"):
            self.off(Page(s, workflow="w2")).queue()

    def test_the_other_two_ways(self):
        s = self.serve()
        page = self.off(Page(s, on_llm_offline="pass user_prompt through",
                             user_prompt="typed"))
        self.assertEqual(page.queue()[1], {1: "typed"})
        page.widgets["on_llm_offline"] = "stop with an error"
        with self.assertRaisesRegex(RuntimeError, "unreachable"):
            page.queue()


class Story(Case):
    def test_same_request_is_answered_from_memory(self):
        n = [0]

        def answer(payload):
            n[0] += 1
            return "[SHEET]\nsheet %d\n[PROMPT]\nprompt %d" % (n[0], n[0])
        page = Page(self.serve(answer), story_mode=True)
        _c, out, ui = page.queue()
        self.assertEqual((out[1], ui["story_sheet"]), ("prompt 1", ["sheet 1"]))
        page.widgets["story_sheet"] = "sheet 1"     # what the page does with it
        self.assertEqual(page.queue()[1][1], "prompt 1")
        self.assertEqual(n[0], 1)
        # Every setting that shapes the request counts.
        for name, value in (("audio_role", nodes.AUDIO_ROLES[1]),
                            ("video_role", nodes.VIDEO_ROLES[1]),
                            ("enable_min_p", False), ("seed", 2)):
            before = n[0]
            page.queue()
            page.widgets[name] = value
            page.queue()
            self.assertGreater(n[0], before, name)

    def test_a_sheet_without_a_prompt(self):
        page = Page(self.serve(lambda p: "[SHEET]\nx"), story_mode=True)
        with self.assertRaisesRegex(RuntimeError, r"no \[PROMPT\]"):
            page.queue()


class Sequence(Case):
    def page(self, n=3, extra_lines=0, **kw):
        s = self.serve(writer(extra_lines))
        page = Page(s, **kw)
        page.wired = set(range(1, n + 1))
        return s, page

    def test_plan_then_each_video(self):
        s, page = self.page()
        _c, out, ui = page.queue()
        self.assertEqual(asked(s), ["plan", 1, 2, 3])
        self.assertEqual(out, {1: "text 1 #1", 2: "text 2 #2", 3: "text 3 #3"})
        self.assertEqual(page.saved["coco"]["nodes"]["5"]["prompts"]["3"], "text 3 #3")

    def test_an_extra_plan_line_adds_no_video(self):
        s, page = self.page(2, extra_lines=1)
        for seed in range(3):
            page.widgets["seed"] = seed
            _c, out, ui = page.queue()
            self.assertEqual(sorted(out), [1, 2])
            self.assertIn("Sequence of 2 videos", ui["text"][0])
            self.assertNotIn("VIDEO 3", page.props["cocoSequence"])
        self.assertEqual(asked(s), ["plan", 1, 2, 1, 2, 1, 2])

    def test_another_workflow_starts_from_nothing(self):
        s, page = self.page(3)
        page.queue()
        asked(s)
        other = Page(s, workflow="w2", user_prompt="another story")
        other.wired = {1, 2}
        _c, out, _ui = other.queue()
        self.assertEqual(sorted(out), [1, 2])
        self.assertNotIn("CURRENT BIBLE", s.requests[0]["messages"][0]["content"])

    def test_a_video_wired_later_runs_the_node_again(self):
        s, page = self.page(2)
        one, _out, _ui = page.queue()
        page.wired.add(3)
        two, out, _ui = page.queue()
        self.assertNotEqual(one, two)
        self.assertEqual(sorted(out), [1, 2, 3])
        # Switching some off, then on again, changes nothing: all have a prompt.
        page.off = {1, 3}
        self.assertEqual(page.queue()[0], two)
        page.off = set()
        self.assertEqual(page.queue()[0], two)

    def test_from_one_prompt_to_a_sequence_and_back(self):
        s, page = self.page(1)
        write = writer()
        s.answer = lambda p: (write(p) if "[SEQUENCE " in p["messages"][0]["content"]
                              else "one prompt")
        first, out, _ui = page.queue()
        self.assertEqual(out, {1: "one prompt"})
        page.wired = {1, 2}
        second, out, _ui = page.queue()
        self.assertEqual(sorted(out), [1, 2])
        page.wired = {1}
        third, out, _ui = page.queue()
        self.assertEqual((third, out), (first, {1: "one prompt"}))
        self.assertNotEqual(first, second)

    def test_one_video_again_without_a_new_plan_even_after_a_restart(self):
        s, page = self.page(3)
        page.queue()
        asked(s)
        for only in (2, 1, 3):
            pack.restart()
            page.off = {1, 2, 3} - {only}
            _c, out, ui = page.queue()
            self.assertEqual(asked(s), [only])
            self.assertEqual(sorted(out), [1, 2, 3])
            self.assertIn("Sequence of 3 videos", ui["text"][0])

    def test_rewrite_videos(self):
        s, page = self.page(3)
        before = page.queue()[1]
        asked(s)
        page.widgets["rewrite_videos"] = "2"
        after = page.queue()[1]
        self.assertEqual(asked(s), [2])
        self.assertEqual([k for k in after if after[k] != before[k]], [2])

    def test_a_new_request_gets_a_new_plan(self):
        s, page = self.page(2)
        page.queue()
        page.widgets["user_prompt"] = "something else"
        asked(s)
        page.queue()
        self.assertEqual(asked(s), ["plan", 1, 2])

    def test_unplugging_the_last_video_shortens_the_story(self):
        s, page = self.page(3)
        page.queue()
        page.wired = {1, 2}
        _c, out, ui = page.queue()
        self.assertEqual(sorted(out), [1, 2])
        self.assertIn("Sequence of 2 videos", ui["text"][0])

    def test_the_sheet_found_on_disk_when_the_page_never_got_it(self):
        s, page = self.page(2)
        page.queue()
        page.props = {}
        pack.restart()
        page.widgets["rewrite_videos"] = "2"
        asked(s)
        self.assertEqual(sorted(page.queue()[1]), [1, 2])
        self.assertEqual(asked(s), [2])

    def test_a_script_finds_its_sheet_for_the_same_story_only(self):
        s, page = self.page(3)
        run = lambda: LLMPromptStudio().generate(  # noqa: E731
            prompt=page.graph(), unique_id="5", **page.widgets)["result"]
        run()
        asked(s)
        page.off = {1, 3}                # only sends the branch of video 2
        self.assertEqual(len([t for t in run() if t.startswith("text")]), 3)
        self.assertEqual(asked(s), [2])
        page.off, page.wired = set(), {1, 2}
        page.widgets["user_prompt"] = "another story"
        self.assertEqual(len([t for t in run() if t.startswith("text")]), 2)

    def test_an_error_names_the_video(self):
        write = writer()

        def answer(payload):
            if "VIDEO 2:" in payload["messages"][-1]["content"]:
                raise Refused(500, "model crashed")
            return write(payload)
        s = self.serve(answer)
        page = Page(s)
        page.wired = {1, 2}
        with self.assertRaisesRegex(RuntimeError, "video 2:[^$]*model crashed"):
            page.queue()

    def test_llm_off_sends_the_sheet(self):
        s, page = self.page(2)
        before = page.queue()[1]
        page.widgets["enabled"] = False
        asked(s)
        self.assertEqual(page.queue()[1], before)
        self.assertEqual(asked(s), [])

    def test_cancel_stops_before_the_next_video(self):
        s, page = self.page(4)

        class Interrupted(BaseException):
            pass
        mm = types.ModuleType("comfy.model_management")
        mm.processing_interrupted = lambda: False

        def throw():
            if len(s.requests) >= 2:
                raise Interrupted()
        mm.throw_exception_if_processing_interrupted = throw
        sys.modules["comfy.model_management"] = mm
        self.addCleanup(sys.modules.pop, "comfy.model_management")
        with self.assertRaises(Interrupted):
            page.queue()
        self.assertEqual(asked(s), ["plan", 1])

    def test_in_a_subgraph(self):
        node = Page(self.serve()).png()["workflow"]["nodes"][0]
        node["properties"] = {"cocoSequence": "right"}
        wrong = dict(node, properties={"cocoSequence": "wrong"})
        png = {"workflow": {"id": "w", "nodes": [{"id": 12, "type": "sg-b"}],
                            "definitions": {"subgraphs": [
                                {"id": "sg-a", "nodes": [wrong]},
                                {"id": "sg-b", "nodes": [node]}]}}}
        self.assertEqual(nodes._load_sheet(png, "12:5", "", "")[0], "right")
        self.assertEqual(nodes._load_sheet(png, "5", "", "")[0], "")


class Frames(unittest.TestCase):
    def test_spread_over_the_whole_clip(self):
        self.assertEqual(nodes._pick_frame_indices(100, 4, 3), [0, 48, 96])
        self.assertEqual(nodes._pick_frame_indices(100, 1, 0), [])
        self.assertEqual(nodes._pick_frame_indices(2, 1, 8), [0, 1])


if __name__ == "__main__":
    unittest.main()
