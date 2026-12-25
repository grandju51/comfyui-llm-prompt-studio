# -*- coding: utf-8 -*-
"""Cards, tag tools and Ideogram captions."""

import json
import unittest

import pack  # noqa: F401
from coco import prompt_templates as cards
from coco.ideogram4_json import tidy_caption
from coco.nodes import _split_by_video, _split_story, _video_list
from coco.tags import (
    NEGATIVE_PRESETS, TAG_CARDS, LLMNegativePrompt, escape_parentheses,
    split_negative,
)


class Cards(unittest.TestCase):
    def test_every_name_has_its_card(self):
        self.assertEqual(sorted(cards.TEMPLATE_ORDER), sorted(cards.TEMPLATES))
        for old, new in cards.LEGACY_NAMES.items():
            self.assertIn(new, cards.TEMPLATES, old)
            self.assertNotIn(old, cards.TEMPLATES)
        self.assertLessEqual(TAG_CARDS, set(cards.TEMPLATES))
        self.assertLessEqual(set(cards.IDEOGRAM4_JSON_CARDS), set(cards.TEMPLATES))

    def test_no_slash_in_a_name(self):
        # ComfyUI would split it into nested menus.
        self.assertEqual([n for n in cards.TEMPLATE_ORDER if "/" in n], [])

    def test_the_negative_line_is_asked_where_it_is_read(self):
        for name in TAG_CARDS | {"Wan 2.2 (video)"}:
            self.assertIn('"Negative prompt:"', cards.TEMPLATES[name], name)
            self.assertNotIn("%s", cards.TEMPLATES[name], name)


class Parentheses(unittest.TestCase):
    def test_names_are_escaped_weights_are_not(self):
        for text, wanted in {
            "1girl, frieren (sousou no frieren), smile":
                r"1girl, frieren \(sousou no frieren\), smile",
            "frieren_(sousou_no_frieren)": r"frieren_\(sousou_no_frieren\)",
            "(red hat:1.2), ((masterpiece)), 1girl": None,
            "a (red:1.2) hat": None,
            r"saber \(fate\)": None,
            "(frieren (sousou no frieren):1.2)":
                r"(frieren \(sousou no frieren\):1.2)",
            "smile :), hat": r"smile :\), hat",
            "open ( x": r"open \( x",
            "": None,
        }.items():
            self.assertEqual(escape_parentheses(text), wanted or text)

    def test_twice_is_once(self):
        once = escape_parentheses("a (b), c :)")
        self.assertEqual(escape_parentheses(once), once)


class Negative(unittest.TestCase):
    def test_split(self):
        for text, wanted in {
            "a cat\nNegative prompt: hat, rain": ("a cat", "hat, rain"),
            "a cat. **Negative prompt:** hat": ("a cat.", "hat"),
            "Negative prompt: hat\nPrompt: a cat": ("a cat", "hat"),
            "a cat, negative space": ("a cat, negative space", ""),
            "Negative prompt: hat": ("Negative prompt: hat", ""),
            "": ("", ""),
        }.items():
            self.assertEqual(split_negative(text), wanted)

    def test_node(self):
        build = LLMNegativePrompt().build
        self.assertEqual(build("none"), ("",))
        self.assertEqual(build("Wan 2.2"), (NEGATIVE_PRESETS["Wan 2.2"],))
        raw = "<think>Negative prompt: no</think>a cat\nNegative prompt: rain, blurry"
        self.assertEqual(build("SDXL", "hat", raw),
                         (NEGATIVE_PRESETS["SDXL"] + ", hat, rain",))
        seq = "[PLAN]\nx\n\n[VIDEO 1]\na\nNegative prompt: rain\n\n[VIDEO 2]\nb"
        self.assertEqual(build("none", "", seq, 1), ("rain",))
        self.assertEqual(build("none", "", seq, 2), ("",))
        self.assertEqual(build("none", "", seq, 3), ("",))


class Ideogram(unittest.TestCase):
    caption = {"high_level_description": "a cat", "compositional_deconstruction": {
        "background": "a wall", "elements": [{"type": "obj", "desc": "a cat"}]}}

    def test_whatever_is_written_around(self):
        body = json.dumps(self.caption, indent=1)
        wanted = tidy_caption(body)[0]
        for text in ("```json\n%s\n```", "Here is {the} JSON: %s", "%s\nHope {it} helps",
                     "{note} %s {end}"):
            self.assertEqual(tidy_caption(text % body)[0], wanted, text)
        self.assertEqual(tidy_caption(body.replace("}\n  ]", "},\n  ]"))[0], wanted)

    def test_a_broken_caption_is_not_replaced_by_a_piece_of_it(self):
        broken = json.dumps(self.caption)[:-3]
        for text in (broken, "no json", "{}", '{"a": 1}', ""):
            with self.assertRaises(ValueError):
                tidy_caption(text)


class Texts(unittest.TestCase):
    def test_story_answer(self):
        self.assertEqual(_split_story("[SHEET]\na\n[/SHEET]\n[PROMPT]\nb"), ("a", "b"))
        self.assertEqual(_split_story("just a prompt"), ("", "just a prompt"))

    def test_video_numbers(self):
        self.assertEqual(_video_list("2, 4-5"), {2, 4, 5})
        self.assertEqual(_video_list("all"), set())
        self.assertEqual(_split_by_video("A city. Video 1: a dog, video 2: a cat"),
                         {1: "A city.\na dog", 2: "A city.\na cat"})


if __name__ == "__main__":
    unittest.main()
