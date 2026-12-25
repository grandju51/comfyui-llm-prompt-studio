# -*- coding: utf-8 -*-
import json
import os
import stat
import unittest

import pack
from coco import llm_server, store
from fake_llm import FakeLLM

MINE, OTHER = "http://192.168.0.10:8000/v1", "http://evil.example/v1"
KEY = "sk-very-secret-123"


def coco(**inputs):
    return {"class_type": "LLMPromptStudio", "inputs": dict(
        {"base_url": MINE, "api_key": KEY, "user_prompt": "x"}, **inputs)}


class Keys(unittest.TestCase):
    def setUp(self):
        pack.forget()

    def test_a_key_only_goes_to_its_own_server(self):
        p = store.save_key(MINE, KEY)
        self.assertRegex(p, r"^\(saved key #[0-9a-f]{8}\)$")
        self.assertEqual(store.real_key(MINE + "/chat/completions", p), KEY)
        self.assertEqual(store.real_key("http://192.168.0.10:8000/x", p), KEY)
        for url in (OTHER, "http://192.168.0.10:8001/v1", "https://192.168.0.10:8000",
                    "http://192.168.0.10:8000@evil.example/v1", "", None):
            self.assertEqual(store.real_key(url, p), "", url)

    def test_the_placeholder_tells_nothing_about_the_key(self):
        first = store.save_key(MINE, KEY)
        self.assertEqual(store.save_key(MINE, KEY), first)
        pack.forget()
        self.assertNotEqual(store.save_key(MINE, KEY), first)

    def test_unknown_placeholder_falls_back_on_the_same_server(self):
        store.save_key(MINE, KEY)
        self.assertEqual(store.real_key(MINE, "(saved key #00000000)"), KEY)
        self.assertEqual(store.real_key(OTHER, "(saved key #00000000)"), "")
        self.assertTrue(store.key_is_missing(OTHER, "(saved key #00000000)"))

    def test_what_is_not_a_secret_stays(self):
        for value in ("lm-studio", "", "none", "EMPTY", "(saved key #0123abcd)", None):
            self.assertFalse(store.is_secret(value), value)
        self.assertEqual(store.real_key(MINE, "lm-studio"), "lm-studio")

    def test_the_file_is_private(self):
        store.save_key(MINE, KEY)
        self.assertEqual(stat.S_IMODE(os.stat(store._KEYS.path).st_mode), 0o600)

    def test_the_server_gets_the_real_key(self):
        with FakeLLM(key=KEY) as s:
            p = store.save_key(s.url, KEY)
            self.assertEqual(llm_server.list_models(s.url, p), ["test-model"])
            self.assertEqual(s.keys, ["Bearer " + KEY])
            self.assertEqual(llm_server.reachable(s.url, "bad"), (True, "key refused"))


class Images(unittest.TestCase):
    """What ComfyUI writes in a PNG: the graph, the workflow, extra_pnginfo."""

    def setUp(self):
        pack.forget()

    def queue(self, graph, workflow=None):
        data = {"prompt": graph}
        if workflow is not None:
            data["extra_data"] = {"extra_pnginfo": {"workflow": workflow}}
        return store.on_prompt(data)

    def test_no_key_anywhere(self):
        sub = "5b1c"
        workflow = {
            "id": "w1",
            "nodes": [
                {"id": 1, "type": "LLMPromptStudio", "widgets_values": [MINE, KEY]},
                {"id": 2, "type": "PrimitiveNode", "widgets_values": [KEY, "fixed"]},
                {"id": 3, "type": sub, "widgets_values": [KEY]},
                {"id": 4, "type": "SomebodyElse", "widgets_values": ["x"]}],
            "definitions": {"subgraphs": [{"id": sub, "nodes": [
                {"id": 5, "type": "LLMTextTokenPreview", "widgets_values": [KEY]}]}]}}
        data = self.queue({"1": coco(), "2": {
            "class_type": "LLMTextTokenPreview",
            "inputs": {"base_url": MINE, "api_key": KEY}}}, workflow)
        self.assertNotIn(KEY, json.dumps(data))
        p = data["prompt"]["1"]["inputs"]["api_key"]
        self.assertEqual(p, data["prompt"]["2"]["inputs"]["api_key"])
        self.assertEqual(store.real_key(MINE, p), KEY)
        # The same key keeps its number, or a fixed seed would never be cached.
        again = self.queue({"1": coco()})
        self.assertEqual(again["prompt"]["1"]["inputs"]["api_key"], p)

    def test_a_script_s_key_is_not_written_to_disk(self):
        self.queue({"1": coco()})
        self.assertEqual(store._KEYS.read(), {})

    def test_a_bypassed_node_is_cleaned_too(self):
        store.save_key(MINE, KEY)
        data = self.queue({"9": {"class_type": "SaveImage", "inputs": {}}},
                          {"nodes": [{"type": "LLMPromptStudio",
                                      "widgets_values": [MINE, KEY]}]})
        self.assertNotIn(KEY, json.dumps(data))

    def test_a_key_typed_in_a_node_wired_to_the_box(self):
        def text(value):
            return {"class_type": "PrimitiveString", "inputs": {"value": value}}

        workflow = {"nodes": [{"type": "PrimitiveString", "widgets_values": [KEY]},
                              {"type": "LLMPromptStudio", "widgets_values": [MINE, ""]}]}
        data = self.queue({"1": coco(api_key=["2", 0]), "2": text(KEY),
                           "3": coco(api_key=["2", 0])}, workflow)
        self.assertNotIn(KEY, json.dumps(data))
        self.assertEqual(store.real_key(MINE, data["prompt"]["2"]["inputs"]["value"]), KEY)
        # The same text used elsewhere has to stay the text it is.
        data = self.queue({"1": coco(api_key=["2", 0]), "2": text(KEY),
                           "3": {"class_type": "Other", "inputs": {"token": ["2", 0]}}})
        self.assertEqual(data["prompt"]["2"]["inputs"]["value"], KEY)

    def test_an_address_wired_from_another_node(self):
        graph = {"1": coco(base_url=["2", 0]),
                 "2": {"class_type": "PrimitiveString", "inputs": {"value": MINE}},
                 "3": coco(base_url=["4", 0]),
                 "4": {"class_type": "Unknown", "inputs": {"a": "x", "b": "y"}}}
        data = self.queue(graph)
        first = data["prompt"]["1"]["inputs"]["api_key"]
        self.assertEqual(store.real_key(OTHER, first), "")
        self.assertEqual(store.real_key(MINE, first), KEY)

    def test_an_address_nobody_can_read_is_bound_on_first_use(self):
        data = self.queue({"3": coco(base_url=["4", 0]),
                           "4": {"class_type": "Unknown", "inputs": {"a": "x", "b": "y"}}})
        p = data["prompt"]["3"]["inputs"]["api_key"]
        self.assertEqual(store.real_key(MINE, p), KEY)
        self.assertEqual(store.real_key(OTHER, p), "")

    def test_the_final_prompt_gets_in_even_from_the_cache(self):
        first = self.queue({"1": coco()}, {"id": "w1"})
        png = first["extra_data"]["extra_pnginfo"]
        store.record_result(png, first["prompt"], "1", {"prompt": "final"})
        self.assertEqual(png["coco"]["nodes"]["1"]["prompt"], "final")
        # Queued again with the same inputs: the node will not run. IS_CHANGED
        # only sees a copy of the metadata.
        second = self.queue({"1": coco()}, {"id": "w1"})
        live = second["extra_data"]["extra_pnginfo"]
        copy = json.loads(json.dumps(live))
        store.recall_result(copy, second["prompt"], "1")
        self.assertEqual(live["coco"]["nodes"]["1"]["prompt"], "final")
        # Another idea: nothing to recall.
        third = self.queue({"1": coco(user_prompt="other")}, {"id": "w1"})
        live = third["extra_data"]["extra_pnginfo"]
        store.recall_result(json.loads(json.dumps(live)), third["prompt"], "1")
        self.assertEqual(live["coco"]["nodes"], {})

    def test_graphs_without_coco_are_left_alone(self):
        data = {"prompt": {"1": {"class_type": "KSampler", "inputs": {}}}}
        self.assertEqual(store.on_prompt(json.loads(json.dumps(data))), data)

    def test_never_loses_a_prompt(self):
        for data in ({}, {"prompt": None}, {"prompt": {"1": None}},
                     {"prompt": {"1": coco()}, "extra_data": {"extra_pnginfo": None}}):
            self.assertIs(store.on_prompt(data), data)


class Files(unittest.TestCase):
    def test_capped_oldest_first(self):
        f = store.JsonFile("capped.json", cap=3)
        for i in range(5):
            f.put("k%d" % i, {"n": i})
            f._data["k%d" % i]["time"] = "2026-01-0%d" % (i + 1)
        self.assertEqual(sorted(f.read()), ["k2", "k3", "k4"])

    def test_an_unreadable_file_is_kept_aside(self):
        f = store.JsonFile("broken.json")
        with open(f.path, "w") as out:
            out.write("{ not json")
        self.assertEqual(f.read(), {})
        f.put("a", {"b": 1})
        self.assertTrue(os.path.exists(f.path + ".unreadable"))
        self.assertEqual(store.JsonFile("broken.json").get("a")["b"], 1)

    def test_scopes(self):
        a = {"workflow": {"id": "w1"}}
        self.assertNotEqual(store.scope(1, a, {}), store.scope(1, {"workflow": {"id": "w2"}}, {}))
        graph = {"1": {"class_type": "A", "inputs": {"text": "x"}}}
        same = {"1": {"class_type": "A", "inputs": {"text": "y"}}}
        other = {"1": {"class_type": "B", "inputs": {}}}
        self.assertEqual(store.scope(1, None, graph), store.scope(1, {}, same))
        self.assertNotEqual(store.scope(1, None, graph), store.scope(1, None, other))
        nil = {"workflow": {"id": "00000000-0000-0000-0000-000000000000"}}
        self.assertEqual(store.scope(1, nil, graph), store.scope(1, None, graph))


if __name__ == "__main__":
    unittest.main()
