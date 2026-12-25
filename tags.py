# -*- coding: utf-8 -*-
"""
What the CFG models driven by tags (Anima, Illustrious, SDXL) and Wan need on
top of a prompt: a separate negative, and parentheses ComfyUI does not eat.
"""

import re

from .thinking import strip_before_tags

# Cards whose prompt is read with ComfyUI's weight syntax in mind: there,
# "frieren (sousou no frieren)" loses its parentheses and weighs 1.1.
TAG_CARDS = {"Anima base v1", "Illustrious", "SDXL"}

# ------------------------------------------------------------------- negative
# "Negative prompt:" opens a line of its own, as the cards ask - or sits in the
# middle of the only line, which is how small models understand it.
_NEGATIVE = re.compile(
    r"(?:^[ \t*_#>\-]*negative(?:[ _]prompt)?|[*_]*\bnegative[ _]prompt)"
    r"[*_ \t]*:[*_ \t]*", re.I | re.M)


def split_negative(text: str):
    """(prompt, negative) out of an answer that may hold both.

    Left inside the prompt, the line asks the image model for exactly what the
    user wanted to avoid. An answer that is nothing but a negative is returned
    whole: an empty prompt would be worse.
    """
    m = _NEGATIVE.search(text or "")
    if not m:
        return text, ""
    positive, negative = text[:m.start()], text[m.end():]
    if not positive.strip():
        # Written the wrong way round: one line of negative, then the prompt.
        negative, _, positive = negative.partition("\n")
        positive = re.sub(r"(?i)^\W*(?:positive[ _])?prompt\W*:\W*", "", positive)
    positive = positive.strip().rstrip(",;-*_ \t\n")
    negative = " ".join(negative.replace("`", "").split()).strip(" *_")
    return (positive, negative) if positive else (text, "")


# ---------------------------------------------------------------- parentheses
_WEIGHT = re.compile(r":\s*-?\d*\.?\d+\s*$")


def escape_parentheses(text: str) -> str:
    """Escape the parentheses that belong to the words, not to the weights.

    A weight opens a tag, "(red hat:1.2)" or "((masterpiece))". A pair that
    follows a word inside a tag is part of its name, "frieren (sousou no
    frieren)", unless it ends with a number: "a (red:1.2) hat". What is already
    escaped is left alone, and so is what is not a pair, except that a lone
    parenthesis is escaped too: it would shift every weight after it.
    """
    out, stack, i = [], [], 0
    while i < len(text):
        c = text[i]
        if c == "\\" and i + 1 < len(text):
            out.append(text[i:i + 2])
            i += 2
            continue
        if c == "(":
            before = text[:i].rstrip(" _")
            follows = bool(before) and (before[-1].isalnum() or before[-1] in "'\"!?.)")
            stack.append((len(out), follows))
        elif c == ")":
            if not stack:
                c = "\\)"
            else:
                at, follows = stack.pop()
                if follows and not _WEIGHT.search("".join(out[at + 1:])):
                    out[at], c = "\\(", "\\)"
        out.append(c)
        i += 1
    for at, _follows in stack:
        out[at] = "\\("
    return "".join(out)


# ------------------------------------------------------------------- the node
# From the models' own pages: Anima's and Illustrious's model cards, and
# sample_neg_prompt in Wan 2.2's configuration (it is meant to stay in Chinese).
# SDXL has no official one: the usual words, and few of them.
NEGATIVE_PRESETS = {
    "none": "",
    "Anima base": (
        "worst quality, low quality, score_1, score_2, score_3, artist name, "
        "blurry, jpeg artifacts, chromatic aberration"),
    "Illustrious": (
        "worst quality, comic, multiple views, bad quality, low quality, lowres, "
        "displeasing, very displeasing, bad anatomy, bad hands, scan artifacts, "
        "monochrome, greyscale, signature, twitter username, jpeg artifacts, "
        "2koma, 4koma, guro, extra digits, fewer digits"),
    "SDXL": (
        "low quality, blurry, jpeg artifacts, bad anatomy, deformed hands, "
        "watermark, text"),
    "Wan 2.2": (
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
        "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
        "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"),
}

_THINK_TAGS = "</think>,</mm:think>,</thinking>,</reasoning>"
_VIDEO = re.compile(r"^\[VIDEO (\d+)\]$", re.M)


def negative_of(raw_response: str, video: int = 1) -> str:
    """The negative the LLM wrote, read from coco's raw_response output."""
    text = raw_response or ""
    marks = list(_VIDEO.finditer(text))
    if marks:
        # A sequence: one section per video written during that run.
        for i, m in enumerate(marks):
            if int(m.group(1)) == int(video):
                end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
                text = text[m.end():end]
                break
        else:
            return ""
    return split_negative(strip_before_tags(text, _THINK_TAGS))[1]


def join_negatives(*parts) -> str:
    """The parts one after the other, without saying a thing twice."""
    out, seen = [], set()
    for part in parts:
        words = [w.strip() for w in re.split(r"[,，\n]", part or "")]
        kept = [w for w in words if w and w.lower() not in seen]
        seen.update(w.lower() for w in kept)
        if kept and len(kept) == len([w for w in words if w]):
            out.append(part.strip().strip(",，"))     # untouched: as written
        elif kept:
            out.append(", ".join(kept))
    return ", ".join(out)


class LLMNegativePrompt:
    """The negative prompt: a base one, plus what the LLM wrote for this image."""

    CATEGORY = "LLM Prompt Studio"
    FUNCTION = "build"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("negative",)
    OUTPUT_TOOLTIPS = ("Wire it to the text of your negative CLIP Text Encode.",)
    DESCRIPTION = ("Builds the negative prompt: the usual one of the model, your own "
                   "words, and what the LLM wrote on its \"Negative prompt:\" line. "
                   "Only useful with CFG above 1.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (list(NEGATIVE_PRESETS), {
                    "default": "none",
                    "tooltip": "The negative recommended for the model. Leave "
                               "'none' to use only your own words."}),
                "extra": ("STRING", {"multiline": True, "default": "",
                    "tooltip": "Your own words, added to every negative."}),
            },
            "optional": {
                "raw_response": ("STRING", {"forceInput": True,
                    "tooltip": "Wire coco's raw_response here: what you asked to "
                               "avoid, as the LLM wrote it, is added."}),
                "video": ("INT", {"default": 1, "min": 1, "max": 16,
                    "tooltip": "Sequence mode only: the video this negative is "
                               "for."}),
            },
        }

    def build(self, preset, extra="", raw_response="", video=1):
        return (join_negatives(NEGATIVE_PRESETS.get(preset, ""), extra,
                               negative_of(raw_response, video)),)


NODE_CLASS_MAPPINGS = {"LLMNegativePrompt": LLMNegativePrompt}
NODE_DISPLAY_NAME_MAPPINGS = {"LLMNegativePrompt": "Negative prompt (for coco)"}
