# -*- coding: utf-8 -*-
"""Prompts read back from image files."""

import json
import os
import tempfile
import unittest

import pack  # noqa: F401
from coco import civitai_prompt as loader

try:
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
except ImportError:                                     # pragma: no cover
    Image = None


def graph(**nodes):
    """{"3": ("KSampler", {...})} -> API graph"""
    return {k.lstrip("n"): {"class_type": c, "inputs": i}
            for k, (c, i) in nodes.items()}


def encode(text):
    return ("CLIPTextEncode", {"text": text, "clip": ["1", 0]})


def read(api, **coco):
    got = loader.parse_comfy_api(json.dumps(api), coco)
    return got and got[:2]


COCO = ("LLMPromptStudio", {"user_prompt": "an idea", "system_prompt": "card"})


class Graphs(unittest.TestCase):
    def test_typed_texts(self):
        self.assertEqual(read(graph(
            n1=encode("bad"), n2=encode("good"),
            n3=("KSampler", {"positive": ["2", 0], "negative": ["1", 0]}))),
            ("good", "bad"))

    def test_the_final_prompt_of_coco(self):
        api = graph(n9=COCO, n1=encode("ugly"), n2=encode(["9", 0]),
                    n3=("KSampler", {"positive": ["2", 0], "negative": ["1", 0]}))
        self.assertEqual(read(api, **{"9": {"prompt": "the final one"}}),
                         ("the final one", "ugly"))
        # An older image only holds the idea - never the negative instead.
        pos, neg, label = loader.parse_comfy_api(json.dumps(api), {})
        self.assertEqual((pos, neg), ("an idea", "ugly"))
        self.assertIn("idea", label)

    def test_the_prompt_of_one_video(self):
        api = graph(n9=COCO, n2=encode(["9", 4]),
                    n3=("KSampler", {"positive": ["2", 0]}))
        self.assertEqual(read(api, **{"9": {"prompt": "one", "prompts": {
            "1": "one", "3": "three"}}}), ("three", ""))

    def test_the_negative_node(self):
        api = graph(n9=COCO, n2=encode(["9", 0]), n1=encode(["8", 0]),
                    n8=("LLMNegativePrompt", {"preset": "none", "extra": "hat",
                                              "raw_response": ["9", 1]}),
                    n3=("KSampler", {"positive": ["2", 0], "negative": ["1", 0]}))
        self.assertEqual(read(api, **{"9": {"prompt": "p", "negative": "rain"}}),
                         ("p", "hat, rain"))

    def test_flux(self):
        guider = ("BasicGuider", {"model": ["7", 0], "conditioning": ["4", 0]})
        sampler = ("SamplerCustomAdvanced", {"guider": ["5", 0], "noise": ["6", 0]})
        flux = ("CLIPTextEncodeFlux", {"clip_l": "tags", "t5xxl": "a long text"})
        for name, encoder in (("typed", flux), ("wired", encode(["2", 0]))):
            api = graph(n1=sampler, n2=("PrimitiveString", {"value": "a long text"}),
                        n3=encoder, n4=("FluxGuidance", {"conditioning": ["3", 0]}),
                        n5=guider)
            self.assertEqual(read(api), ("a long text", ""), name)

    def test_a_zeroed_negative_is_empty(self):
        self.assertEqual(read(graph(
            n2=encode("good"), n4=("ConditioningZeroOut", {"conditioning": ["2", 0]}),
            n3=("KSampler", {"positive": ["2", 0], "negative": ["4", 0]}))),
            ("good", ""))

    def test_controlnet_hands_on_both(self):
        self.assertEqual(read(graph(
            n1=encode("bad"), n2=encode("good"),
            n4=("ControlNetApplyAdvanced", {"positive": ["2", 0], "negative": ["1", 0]}),
            n3=("KSampler", {"positive": ["4", 0], "negative": ["4", 1]}))),
            ("good", "bad"))

    def test_an_unknown_text_is_not_replaced_by_the_negative(self):
        api = graph(n9=("SomeOtherLLM", {"seed": 1}), n1=encode("ugly"),
                    n2=encode(["9", 0]),
                    n3=("KSampler", {"positive": ["2", 0], "negative": ["1", 0]}))
        self.assertEqual(read(api), ("", "ugly"))

    def test_two_texts_joined(self):
        self.assertEqual(read(graph(
            n1=("StringConcatenate", {"string_a": "a", "string_b": ["4", 0],
                                      "delimiter": ", "}),
            n4=("PrimitiveString", {"value": "b"}), n2=encode(["1", 0]),
            n3=("KSampler", {"positive": ["2", 0]}))), ("a, b", ""))

    def test_a_loop_ends(self):
        self.assertIsNone(read(graph(n1=("A", {"text": ["2", 0]}),
                                     n2=("B", {"text": ["1", 0]}),
                                     n3=("KSampler", {"positive": ["1", 0]}))))


class Workflows(unittest.TestCase):
    def test_titles(self):
        def wf(*nodes):
            return json.dumps({"nodes": [
                {"type": "CLIPTextEncode", "title": t, "widgets_values": [v]}
                for t, v in nodes]})
        self.assertEqual(loader.parse_comfy_workflow(
            wf(("Negative", "bad"), ("Prompt", "good"))), ("good", "bad"))
        self.assertEqual(loader.parse_comfy_workflow(wf(("Negative", "bad"))),
                         ("", "bad"))


class Exif(unittest.TestCase):
    block = "a cat, été\nNegative prompt: hat\nSteps: 20, Sampler: Euler"

    def test_both_byte_orders(self):
        for order in ("utf-16-le", "utf-16-be"):
            raw = b"UNICODE\x00" + self.block.encode(order)
            self.assertEqual(loader._decode_user_comment(raw), self.block, order)
        for body in (self.block.encode("utf-16"), self.block.encode("utf-8")):
            self.assertEqual(loader._decode_user_comment(b"UNICODE\x00" + body),
                             self.block)
        chinese = "一只猫\nSteps: 20"
        self.assertEqual(loader._decode_user_comment(
            b"UNICODE\x00" + chinese.encode("utf-16-le")), chinese)


@unittest.skipIf(Image is None, "needs pillow")
class Files(unittest.TestCase):
    def save(self, name, **options):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = os.path.join(folder.name, name)
        Image.new("RGB", (8, 8)).save(path, **options)
        return path

    api = graph(n9=COCO, n1=encode("ugly"), n2=encode(["9", 0]),
                n3=("KSampler", {"positive": ["2", 0], "negative": ["1", 0]}))
    coco = {"run": "x", "nodes": {"9": {"prompt": "the final one"}}}

    def test_png(self):
        info = PngInfo()
        info.add_text("prompt", json.dumps(self.api))
        info.add_text("workflow", json.dumps({"nodes": []}))
        info.add_text("coco", json.dumps(self.coco))
        got = loader.extract_prompts(self.save("a.png", pnginfo=info))
        self.assertEqual(got[:3], ("the final one", "ugly", "comfyui prompt graph"))

    def test_webp_written_by_comfyui(self):
        exif = Image.new("RGB", (1, 1)).getexif()
        exif[0x0110] = "prompt:" + json.dumps(self.api)
        exif[0x010F] = "workflow:" + json.dumps({"nodes": []})
        exif[0x010E] = "coco:" + json.dumps(self.coco)
        got = loader.extract_prompts(self.save("a.webp", exif=exif))
        self.assertEqual(got[:2], ("the final one", "ugly"))

    def test_nothing_inside(self):
        self.assertEqual(loader.extract_prompts(self.save("a.png"))[:3],
                         ("", "", "none"))


if __name__ == "__main__":
    unittest.main()
