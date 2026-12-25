# -*- coding: utf-8 -*-
"""
LLM Prompt Studio - a ComfyUI node that talks to an OpenAI-compatible local
server (LM Studio or vLLM) to turn your idea into an optimized image, video or
music prompt.

This file is the node itself: what it asks the LLM, and what it makes of the
answer. The rest is next door:
  prompt_templates.py  the prompt cards, one per image / video / music model
  thinking.py          thinking on, off or how much, for each family of models
  chat.py              the request, and what to change when a server refuses it
  llm_server.py        HTTP, Cancel, model lists, LM Studio's load and unload
  store.py             API keys, last prompts, sequence sheets, image metadata
  tags.py              negative prompts and parentheses, for the tag models
  ideogram4_json.py    the JSON captions of Ideogram 4
"""

import base64
import io
import json
import re
import secrets
import socket
import sys

from . import chat, store
from .chat import LLMError, LLMOffline
from .ideogram4_json import tidy_caption
from .llm_server import (
    check_cancelled, load_model, reachable, remember_model, resolve_model,
    unload_model,
)
from .prompt_templates import (
    IDEOGRAM4_JSON_CARDS, TEMPLATE_ORDER, TEMPLATES, current_name, get_template,
)
from .tags import TAG_CARDS, escape_parentheses, split_negative
from .thinking import (
    THINKING_MODES, message_texts, never_finished_thinking, strip_before_tags,
    system_content,
)

# Chat turns kept per node: { store.scope(...): [ {role, content}, ... ] }.
# Only the text turns are kept (images are sent only for the current run).
_HISTORY = {}


# How many image sockets the node ADVERTISES. Each connected socket becomes one
# picture, announced to the LLM as <Picture N> following the socket order - the
# reference label MiniMax H3 uses in its own prompt format.
#
# It is a starting pool, not a ceiling: the front-end adds a fresh empty socket
# every time the last one is filled, and _PictureSlots below makes the server
# accept the names it invents. Eight is simply what a node opened without the JS
# extension (or with /object_info as its only source of truth) still offers.
MAX_PICTURES = 8

_PICTURE_NAME = re.compile(r"^image_(\d+)$")


def _picture_slot(name) -> int:
    """The socket number behind an input name, or 0 when it is not a picture.

    "image" is picture 1; "image_7" is picture 7. Slot 1 has no suffix because
    that is the name the node shipped with, and a saved workflow still carries it.
    """
    if name == "image":
        return 1
    m = _PICTURE_NAME.match(name or "")
    n = int(m.group(1)) if m else 0
    return n if n >= 2 else 0


def _picture_socket(n: int):
    """The input declaration for picture ``n``."""
    return ("IMAGE", {
        "tooltip": "Extra reference image. Connected images are numbered in "
                   "socket order, so this one reaches the LLM as <Picture %d> "
                   "when every socket above it is used too. Filling the last "
                   "socket adds another one." % n})


class _PictureSlots(dict):
    """The optional-input dict, which answers to picture sockets it never lists.

    ComfyUI resolves an input by ``name in INPUT_TYPES()["optional"]``
    (comfy_execution/graph.py, get_input_info) and silently DROPS whatever it
    cannot resolve - so a socket the front-end added past the advertised pool
    would reach generate() as nothing at all, and the image wired into it would
    vanish without a word.

    Only the lookups grow. Iteration stays finite - the eight declared sockets
    plus the rest of the block - because that is what /object_info serializes
    for the front-end and what validate_inputs walks; an endless dict there
    would hang the server rather than help it.
    """

    def __contains__(self, key):
        return dict.__contains__(self, key) or bool(_picture_slot(key))

    def __getitem__(self, key):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        n = _picture_slot(key)
        if not n:
            raise KeyError(key)
        return _picture_socket(n)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

# What a connected audio is FOR. The names are MiniMax H3's own relationship
# markers: the node cannot listen to the track, but it can state the role, which
# is the part the prompt has to carry. Definitions come from the reference guide.
# No "/" in a value: ComfyUI reads it as a path separator and splits the entry
# into nested submenus, the same trap TEMPLATE_ORDER carries a warning about.
AUDIO_ROLES = [
    "none - no audio",
    "reuse in full (fully_copy)",
    "reuse in part (partially_copy)",
    "reference the style, timbre or rhythm (reference)",
    "loose atmosphere only (weak_reference)",
    "voice timbre reference for a speaker (reference)",
]
# role -> (retention marker, summary task type, what the marker means)
_AUDIO_ROLE_RULES = {
    AUDIO_ROLES[1]: (
        "fully_copy", "audio reuse",
        "the complete source audio is the target video's complete final audio track"),
    AUDIO_ROLES[2]: (
        "partially_copy", "audio reuse",
        "only part of the timeline or selected audio layers are copied, or other "
        "sounds are added, removed or replaced"),
    AUDIO_ROLES[3]: (
        "reference", "audio reference",
        "the signal is not copied: only timbre, rhythm, music style, dialogue "
        "content or sound texture is referenced"),
    AUDIO_ROLES[4]: (
        "weak_reference", "audio reference",
        "only a broad similarity in category or atmosphere is retained"),
    AUDIO_ROLES[5]: (
        "reference", "audio reference",
        "it is the voice-timbre reference for one speaker: define it as "
        "\"<Audio 1> is the voice-timbre reference for <Subject N> (Sx)\" and reuse "
        "that speaker's existing (Sx) instead of assigning a new one"),
}

# What a connected video is FOR, in H3's own vocabulary. Same trap as above: no
# "/" in a value. A video reaches ComfyUI as a batch of frames, so the node CAN
# show some of them to a vision model - but it still cannot see the frames it did
# not sample, which is why the role is declared separately from the frames.
VIDEO_ROLES = [
    "none - no video",
    "edit the source video (video editing)",
    "continue from the source video (video continuation)",
    "keep its motion, cuts and rhythm (reference)",
    "loose atmosphere or style only (weak_reference)",
]
# role -> (bracketed task type or None, the sentence that defines <Video 1>,
#          how retention_analysis should treat it)
_VIDEO_ROLE_RULES = {
    VIDEO_ROLES[1]: (
        "video editing",
        "<Video 1> is the source video for the target video edit. The target video "
        "is an edited version of <Video 1>.",
        "name what changes and what is kept: partially_preserved when you alter "
        "something in it, and an explicit fully_preserved line for the aspects you "
        "keep untouched, e.g. \"<Video 1> (camera movement, background and pacing): "
        "fully_preserved\""),
    VIDEO_ROLES[2]: (
        "video continuation",
        "<Video 1> is the source video the target video continues from.",
        "state which aspects carry over: subject, setting, camera behaviour and "
        "pacing are usually fully_preserved across the cut"),
    VIDEO_ROLES[3]: (
        None,
        "<Video 1> is the reference for the target video's camera movement, cuts "
        "and temporal structure.",
        "give it one line \"<Video 1> (camera movement, cuts and pacing): "
        "fully_preserved - ...\" and do NOT add a bracketed task type for it"),
    VIDEO_ROLES[4]: (
        None,
        "<Video 1> is a loose atmosphere reference for the target video.",
        "give it one line \"<Video 1> (style and atmosphere): weak_reference - ...\" "
        "and do NOT add a bracketed task type for it"),
}

# Image downscaling presets for vision analysis.
# Megapixel entries keep the aspect ratio and target a total pixel count;
# pixel entries cap the LONGEST side. "original" sends the image untouched.
IMAGE_SIZES = [
    "original",
    "2 MP",
    "1.5 MP",
    "1 MP",
    "768 px",
    "512 px",
]
_IMAGE_SIZE_MP = {"2 MP": 2.0, "1.5 MP": 1.5, "1 MP": 1.0}

# Frames are sent by the dozen, so they get their own (smaller) size ladder.
# Every entry caps the LONGEST side; _target_size reads them from _IMAGE_SIZE_PX.
VIDEO_FRAME_SIZES = [
    "512 px", "384 px", "256 px", "128 px", "768 px", "1024 px", "original",
]
_IMAGE_SIZE_PX = {"1024 px": 1024, "768 px": 768, "512 px": 512,
                  "384 px": 384, "256 px": 256, "128 px": 128}

# Past this many frames a single request gets heavy (roughly 700 vision tokens
# per frame at 512 px). The node warns and obeys: the ceiling is the user's call.
VIDEO_FRAMES_ADVISED = 16


# ------------------------------------------------------------------ story mode
# A series of images telling one story needs the character to keep her clothes
# from scene to scene without the user repeating them. Chat history does not do
# that: it is capped (max_history_turns), so the turn that described the outfit
# falls out, and until then the model has to dig the outfit out of old prompts.
# So the node keeps a SHEET instead - who, wearing what, where, doing what - and
# every run is "the sheet + one change request": the LLM returns the sheet with
# only the touched lines changed, then the full prompt written from it.
#
# The sheet lives in a widget (story_sheet), not on the server: it is saved with
# the workflow, the user can read and fix it, and "new story" is emptying a box.
_STORY_RULES = """\
[STORY MODE - this overrides any earlier rule about outputting only the prompt]
You are writing one image of a SERIES that tells a story. Between images, \
things stay the same unless the user says otherwise. To keep track you \
maintain a STORY SHEET. The user message is a CHANGE REQUEST against that \
sheet, not a new idea: it may be one short sentence ("give her a pink hat"), \
in any language.

The sheet has this shape (one CHARACTER block per character; add a block when \
the request brings in someone new). If the current sheet has another shape, \
rewrite it into this one without losing anything:
CHARACTER 1 - <name or short label>
  identity: <what never changes: face, hair cut and colour, eyes, skin, body, age>
  wearing: <ONLY what is on the body right now: every garment and accessory, \
each with its colour and material>
  not wearing: <garments and accessories that are theirs but OFF the body, \
each with its full description and where it is; "nothing" if none>
SETTING: <place, time of day, light, weather>
OBJECTS: <things and creatures present in the place that matter to the story, \
each with where it is; "nothing" if none>
SCENE: <for THIS image only: pose, action, expression, passing states such as \
wet hair, camera framing>
STYLE: <medium, rendering, mood>

How each line reacts to a request:
- identity: copy it WORD FOR WORD, always. Expressions, wet hair, sweat or \
dirt are passing states and belong in SCENE, never here.
- wearing / not wearing: one garment is on exactly ONE of the two lines. \
Taking a garment off MOVES it, with its full description, from "wearing" to \
"not wearing" and says where it now is (on the sand at her feet, over a chair, \
in her bag). Putting it back on MOVES it back, described exactly as before. \
"She changes into X" means: what X replaces goes to "not wearing", X goes to \
"wearing". "She gets dressed again" means: take the garments from "not \
wearing" - never invent new ones, never read them off a picture. Anything the \
request does not name stays on its line, word for word. A new place, pose or \
action NEVER moves a garment by itself.
- SETTING: keep it unless the request gives another place, time or light.
- OBJECTS: keep each one where it is until the request moves or removes it. \
Garments lying in the place are listed under "not wearing", not here.
- SCENE: rewrite it from the request. If the request does not talk about pose \
or action and the SETTING did not change, keep SCENE as it is. If the SETTING \
changed and no pose is given, write a natural pose for the new place.
- STYLE: keep it unless the request asks for another.
- Never drop a line, never summarise one, never leave one empty: on the first \
image, fill what the request does not say with sensible concrete choices, \
because those choices are what every later image has to repeat.

Attached pictures: they show how things looked BEFORE the story started. On \
the first image (empty sheet) read the identity, the clothes, the place and \
the style from them, as the request says to use them. Once the sheet has \
content, THE SHEET IS THE TRUTH and the pictures are only a likeness \
reference for the face and body: never take clothes, setting, pose or style \
from a picture again, even if it still shows the old ones - unless the \
request explicitly points at a picture for something new.

Answer in EXACTLY this layout, in English, with nothing before or after:
[SHEET]
<the full updated sheet>
[PROMPT]
<the prompt for this image, in the format the instructions above ask for>

The prompt is read by a model that has never seen the other images: describe \
everything again - every character with all of "wearing", the setting, the \
objects, the scene, the style. A garment under "not wearing" is NEVER on the \
body in the prompt: if it is in the current place and could be in frame, \
describe it as an object lying where the sheet says; otherwise leave it out. \
Never write "same as before", "still", "again" or "now", and never mention \
the sheet or the story."""

_STORY_FIRST = ("[CURRENT STORY SHEET]\n(empty - this is the first image of the "
                "story: build the whole sheet from the request)")

_SHEET_TAG = re.compile(r"\[\s*SHEET\s*\]", re.I)
_PROMPT_TAG = re.compile(r"\[\s*PROMPT\s*\]", re.I)
_CLOSE_TAG = re.compile(r"\[\s*/\s*(?:SHEET|PROMPT)\s*\]", re.I)


def _story_block(sheet: str) -> str:
    sheet = (sheet or "").strip()
    return _STORY_RULES + "\n\n" + (
        "[CURRENT STORY SHEET]\n" + sheet if sheet else _STORY_FIRST)


def _split_story(text: str):
    """(sheet, prompt) out of a story-mode answer; either may be "".

    The LAST [PROMPT] wins, and the [SHEET] before it: a reasoning block the cut
    tag did not remove may well quote the layout before the real answer.
    """
    prompts = list(_PROMPT_TAG.finditer(text))
    if not prompts:
        sheets = list(_SHEET_TAG.finditer(text))
        return (text[sheets[-1].end():].strip(), "") if sheets else ("", text.strip())
    cut = prompts[-1]
    head = text[:cut.start()]
    sheets = list(_SHEET_TAG.finditer(head))
    sheet = head[sheets[-1].end():] if sheets else head
    # Some models close the tags they were only asked to open.
    return (_CLOSE_TAG.sub("", sheet).strip(),
            _CLOSE_TAG.sub("", text[cut.end():]).strip())


# The sheet widget changes after every run, so ComfyUI's own cache sees a new
# input on the next queue and runs the node again even on a fixed seed - the
# 2-pass setup the README tells people to use. This answers that second run
# from memory: same request, same seed, and the sheet coming in is the very one
# the last run wrote. { node id: (signature, sheet written, result) }
_STORY_MEMO = {}


# ------------------------------------------------------------ offline fallback
# A workflow queued while the LLM is down used to hand "[LLM ERROR] ..." to the
# image model as its prompt. What to send instead is the user's call: the last
# prompt this node wrote, the user_prompt as typed (right when it already IS a
# prompt the LLM only polishes), or nothing at all.
OFFLINE_MODES = ["reuse last prompt", "pass user_prompt through",
                 "stop with an error"]

# Nodes whose last output was a stand-in. IS_CHANGED re-runs them whatever the
# seed, so a fixed seed does not keep serving the stand-in once the LLM is back.
_DEGRADED = set()


def _offline_result(mode: str, scope: str, target_model: str, user_prompt: str,
                    base_url: str, why: str, sheet: str = ""):
    """What the node returns when the LLM cannot be reached (see OFFLINE_MODES)."""
    head = "[LLM OFFLINE] %s is unreachable (%s)" % (base_url, why)
    if mode.startswith("stop"):
        raise LLMOffline(head)
    if mode.startswith("pass"):
        prompt, note = user_prompt, "user_prompt passed through unchanged"
    else:
        # Filed per node AND per card: a music card's lyrics must never stand in
        # for an image prompt when the same node is switched from one to the other.
        saved = store.LAST_PROMPTS.get("%s|%s" % (scope, target_model))
        if not saved or not saved.get("prompt"):
            raise LLMOffline(head + "\nThis node has no earlier prompt for this "
                             "target model to reuse yet: run it once with the "
                             "LLM up, or set on_llm_offline to pass the "
                             "user_prompt through.")
        prompt = saved["prompt"]
        note = "reused the last prompt (%s)" % saved.get("time", "?")
    _DEGRADED.add(scope)
    msg = "%s - %s" % (head, note)
    print(msg)
    # The preview carries the warning; the prompt output stays clean.
    return {"ui": {"text": ["⚠ LLM OFFLINE - %s\n\n%s" % (note, prompt)],
                   "llm_offline": [msg]},
            "result": (prompt, msg, sheet)}


# ---------------------------------------------------------------- sequence mode
# A long video made of several clips, one prompt per clip. The node has one
# prompt output per video (prompt = video 1, then prompt_2, prompt_3...), and
# how many videos there are is read off the graph: an output counts when it
# feeds a node that really runs. A node switched off with Ctrl+B or Ctrl+M is
# not in what ComfyUI runs, so a video bypassed that way does not count - and
# that is also how ONE video is redone: bypass the others, queue, and only the
# active ones are written again, the others keep their prompt.
#
# Two steps. First a PLAN: a bible (characters, places, objects, sound, style)
# and one line per video. Then one call per active video, which gets the bible,
# the plan and the prompts on either side of it. Small local models write one
# good prompt far better than six at once.
#
# Everything is kept in the SEQUENCE SHEET: bible, plan and every prompt. It is
# saved in the workflow (node.properties, written by the front-end) and read
# back from the workflow ComfyUI hands the node (EXTRA_PNGINFO), with a copy on
# disk (store.SEQUENCES) for a workflow that never got it back. It is NOT a
# widget on purpose: a widget is an input, and an input that changes after
# every run would make ComfyUI render every video again on the next queue.
MAX_VIDEOS = 16


def _video_of_slot(slot) -> int:
    """Output slot -> video number (0: not a prompt output)."""
    if slot == 0:
        return 1
    if isinstance(slot, int) and 3 <= slot < 3 + MAX_VIDEOS - 1:
        return slot - 1
    return 0


def _is_output_class(class_type, classes) -> bool:
    cls = classes.get(class_type)
    if cls is None:
        return True     # unknown: rather count the video than drop it
    try:
        return bool(getattr(cls, "OUTPUT_NODE", False))
    except Exception:
        return True


def _active_videos(graph, unique_id) -> set:
    """The videos whose prompt output feeds, at any depth, a node that saves or
    shows something - i.e. a branch ComfyUI will really run."""
    if not isinstance(graph, dict) or unique_id is None:
        return set()
    uid = str(unique_id)
    consumers, direct = {}, {}
    for nid, node in graph.items():
        if not isinstance(node, dict):
            continue
        for v in (node.get("inputs") or {}).values():
            if (isinstance(v, (list, tuple)) and len(v) == 2
                    and isinstance(v[1], int) and not isinstance(v[1], bool)):
                src = str(v[0])
                consumers.setdefault(src, set()).add(str(nid))
                if src == uid:
                    direct.setdefault(v[1], set()).add(str(nid))
    if not direct:
        return set()
    classes = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", None) or {}

    def reaches_output(start):
        stack, seen = [start], set()
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            node = graph.get(n) or {}
            if _is_output_class(node.get("class_type"), classes):
                return True
            stack.extend(consumers.get(n, ()))
        return False

    active = set()
    for slot, targets in direct.items():
        k = _video_of_slot(slot)
        if k and any(reaches_output(t) for t in targets):
            active.add(k)
    return active


_SEQ_SECTION = re.compile(r"^[ \t*#>]*\[\s*(BIBLE|PLAN|VIDEO\s*(\d+))\s*\][ \t*]*$",
                          re.I | re.M)
_SEQ_CLOSE = re.compile(r"^[ \t*]*\[\s*/[^\]\n]*\][ \t*]*$", re.M)
_SEQ_PLAN_LINE = re.compile(
    r"^[ \t*#>\-]*VIDEO\s*(\d+)\s*\**\s*[:.\-–—]\s*\**\s*(.*)$", re.I)


def _parse_plan(body: str) -> dict:
    plan, cur = {}, None
    for line in body.splitlines():
        m = _SEQ_PLAN_LINE.match(line)
        if m:
            cur = int(m.group(1))
            plan[cur] = m.group(2).strip().rstrip("*").strip()
        elif cur is not None and line.strip():
            plan[cur] = (plan[cur] + " " + line.strip()).strip()
    return plan


def _parse_sequence(text: str):
    """(bible, {video: plan line}, {video: prompt}) out of a sheet or a plan."""
    text = _SEQ_CLOSE.sub("", text or "")
    bible, plan, prompts = "", {}, {}
    marks = list(_SEQ_SECTION.finditer(text))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[m.end():end].strip()
        tag = m.group(1).upper()
        if tag == "BIBLE":
            bible = body
        elif tag == "PLAN":
            plan = _parse_plan(body)
        elif body:
            prompts[int(m.group(2))] = body
    return bible, plan, prompts


def _plan_text(plan: dict) -> str:
    return "\n".join("VIDEO %d: %s" % (k, plan[k]) for k in sorted(plan))


def _build_sequence(bible: str, plan: dict, prompts: dict) -> str:
    parts = ["[BIBLE]", bible.strip(), "", "[PLAN]", _plan_text(plan)]
    for k in sorted(prompts):
        parts += ["", "[VIDEO %d]" % k, prompts[k].strip()]
    return "\n".join(parts).strip() + "\n"


_SEQ_INLINE_TAG = re.compile(r"\[\s*/?\s*(?:VIDEO\s*\d+|PROMPT|PLAN|BIBLE)\s*\]", re.I)


def _clean_video_prompt(text: str, k: int) -> str:
    t = _SEQ_INLINE_TAG.sub("", text or "").strip()
    return re.sub(r"(?i)^\W*video\s*%d\s*[:.\-–—]\s*" % k, "", t).strip()


# "dans la vidéo 2 ...", "video 3:", "clip 4 -": where the user's own text
# puts each video, for the paths that send it on without an LLM.
_VIDEO_MARK = re.compile(r"(?i)\b(?:vid[ée]o|clip)\s*(?:n[°o]\s*)?(\d+)\b\s*[:,.\-–—]?")
_TRAILING_GLUE = re.compile(
    r"(?i)[\s,;]*(?:\b(?:dans|in|la|le|the|et|and|puis|then|de|du|pour|for)\b[\s,;]*)+$")


def _video_list(text) -> set:
    """"2, 3" / "2-4" / "2 3" -> {2, 3, 4}. Empty or unreadable -> empty."""
    out = set()
    for a, b in re.findall(r"(\d+)(?:\s*-\s*(\d+))?", str(text or "")):
        lo, hi = int(a), int(b or a)
        out.update(k for k in range(min(lo, hi), max(lo, hi) + 1)
                   if 1 <= k <= MAX_VIDEOS)
    return out


# A sentence about every video ("9 secondes par vidéo") is not part of the
# video it happens to follow.
_EVERY_VIDEO = re.compile(
    r"(?i)\b(?:par|chaque|toutes?\s+les|pour\s+les|per|each|every|all(?:\s+the)?)"
    r"\s+(?:vid[ée]os?|clips?)\b")
_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)")


def _split_by_video(text: str) -> dict:
    """{video: the user's words for it}. What comes before "video 1" and the
    sentences about every video are shared: they go into each one."""
    text = text or ""
    marks = list(_VIDEO_MARK.finditer(text))
    if not marks:
        return {}
    shared = [text[:marks[0].start()].strip(" \t\n,;")]
    out = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        seg = text[m.end():end]
        if i == len(marks) - 1:
            own = []
            for s in _SENTENCE.findall(seg):
                (shared if _EVERY_VIDEO.search(s) else own).append(s.strip())
            seg = " ".join(x for x in own if x)
        seg = _TRAILING_GLUE.sub("", seg).strip(" \t\n,;")
        if seg:
            k = int(m.group(1))
            out[k] = (out.get(k, "") + " " + seg).strip()
    head = " ".join(x for x in shared if x)
    if head:
        out = {k: head + "\n" + v for k, v in out.items()}
    return out


_SEQ_PLAN_RULES = """\
[SEQUENCE PLANNING - this overrides any earlier rule about what to output]
The user describes ONE story told by a sequence of exactly @N videos for \
@TARGET. Each video is generated on its own, by a model that never sees the \
others, then they are played one after another. You do NOT write the video \
prompts now. You write the BIBLE that keeps every video consistent, and the \
PLAN of what happens in each video.

Numbering: when the request numbers the videos ("video 1", "dans la vidéo 2", \
"clip 3"), follow that numbering exactly - what it puts in video 2 goes in \
VIDEO 2, nowhere else. When it does not, split the story over the @N videos in \
order, giving each a fair share of the action.

The BIBLE has this shape:
CHARACTER 1 - <name or short label>
  identity: <what never changes: face, hair cut and colour, eyes, skin, body, age>
  wearing: <every garment and accessory, each with its colour and material>
  voice: <how they sound if they speak, else "none">
(one block per character, the ones the request only implies included)
PLACES: <each place: its look, time of day, light>
OBJECTS: <things that matter and come back - a watch, a car - with their look>
SOUND: <music, ambience, recurring sounds>
STYLE: <medium, rendering, colour grade, mood - shared by every video>
Where the request says nothing, choose concrete details: every video will \
repeat them, so they must exist.

The PLAN has one line per video, VIDEO 1 to VIDEO @N:
VIDEO <number>: <who, where, what happens, in order; each change of shot \
inside the video written as "then cut to ..."; how it starts and how it ends; \
and whether it CONTINUES the previous video (same place, same moment) or CUTS \
to another place or time>
If the request gives a length per video, plan no more action than fits in it.

Attached pictures show characters, places or a style, as the request says to \
use them: read identity, clothes and look from them into the BIBLE.

Answer in EXACTLY this layout, in English, with nothing before or after:
[BIBLE]
<the bible>
[PLAN]
VIDEO 1: <...>
...
VIDEO @N: <...>"""

_SEQ_PLAN_UPDATE = """\
The current BIBLE and PLAN follow. The request is the whole story again, \
possibly edited: copy every line it does not change WORD FOR WORD, change only \
what it changes, and keep the line of a video it says nothing new about.
[CURRENT BIBLE]
@BIBLE
[CURRENT PLAN]
@PLAN"""

_SEQ_WRITE_RULES = """\
[SEQUENCE MODE - this overrides any earlier rule about what the user message is]
You write the prompt for VIDEO @K of a sequence of @N videos that tell one \
story. Each video is generated on its own by a model that never sees the \
others; they are then played one after another. The user message says what \
happens in VIDEO @K. The bible and the plan below are the truth for the whole \
sequence.

[BIBLE]
@BIBLE

[PLAN]
@PLAN
@NEIGHBOURS
[THE USER'S REQUEST FOR THE WHOLE SEQUENCE - for reference only]
@REQUEST

Rules:
- Write ONLY the prompt for VIDEO @K, in the format the instructions above ask \
for. Nothing before or after it, no title, no "VIDEO @K".
- Keep to what the plan gives VIDEO @K: never borrow an action from another \
video, never tell what happens next.
- The prompt stands alone: describe every character on screen in full from \
the bible (identity and what they wear), the place, the objects that are seen \
and the style - every time, even when the previous video already showed them. \
Never write "same as before", "again", "still", "continues", and never mention \
other videos, the sequence, the plan or the bible.
- The bible's labels are for you only: never write "Place A", "Character 2", \
"The Mother" or "Video 1" in the prompt - describe the place and the person \
instead. A name the user gave a character may be used.
- Continuity: when VIDEO @K CONTINUES the previous video, it starts exactly \
where that one ends - same positions, light, clothes, damage, objects. When \
the plan says it CUTS to another place or time, start fresh there. When the \
NEXT VIDEO is given above, end where it begins.
- A change of shot inside VIDEO @K ("then cut to", "changement de plan") is a \
shot of this one prompt, written with the shot structure the format has (for \
example [Shot 1], [Shot 2]); never a separate prompt."""


def _fill(template: str, **values) -> str:
    for k, v in values.items():
        template = template.replace("@" + k, str(v))
    return template


def _plan_block(n, target, bible, plan) -> str:
    block = _fill(_SEQ_PLAN_RULES, N=n, TARGET=target)
    if bible or plan:
        block += "\n\n" + _fill(_SEQ_PLAN_UPDATE, BIBLE=bible or "(empty)",
                                PLAN=_plan_text(plan) or "(empty)")
    return block


def _write_block(k, n, bible, plan, prev, nxt, request) -> str:
    near = ""
    if prev:
        near += "\n[PREVIOUS VIDEO - VIDEO %d, final]\n%s\n" % (k - 1, prev.strip())
    if nxt:
        near += "\n[NEXT VIDEO - VIDEO %d, final]\n%s\n" % (k + 1, nxt.strip())
    return _fill(_SEQ_WRITE_RULES, K=k, N=n, BIBLE=bible or "(empty)",
                 PLAN=_plan_text(plan) or "(empty)", NEIGHBOURS=near,
                 REQUEST=(request or "").strip())


# ------------------------------------------------- this node, in the workflow
def _workflow_node(png, unique_id):
    """This node as the workflow holds it, or None (a prompt sent by a script).

    Inside a subgraph the id is a path, "12:5": node 5 of the subgraph that node
    12 stands for.
    """
    wf = png.get("workflow") if isinstance(png, dict) else None
    if not isinstance(wf, dict) or unique_id is None:
        return None
    subgraphs = {sg.get("id"): sg for sg in
                 (wf.get("definitions") or {}).get("subgraphs") or []
                 if isinstance(sg, dict)}
    level, node = wf, None
    for part in str(unique_id).split(":"):
        if node is not None:
            level = subgraphs.get(node.get("type"))
        node = next((n for n in (level or {}).get("nodes") or []
                     if isinstance(n, dict) and str(n.get("id")) == part), None)
        if node is None:
            return None
    return node if node.get("type") == store.NODE_CLASS else None


def _wired_videos(png, unique_id):
    """The videos whose prompt output has a wire, switched off or not. None when
    there is no workflow to tell."""
    node = _workflow_node(png, unique_id)
    if node is None:
        return None
    wired = set()
    for out in node.get("outputs") or []:
        name = str(out.get("name") or "") if isinstance(out, dict) else ""
        m = re.match(r"^prompt(?:_(\d+))?$", name)
        if m and out.get("links"):
            wired.add(int(m.group(1) or 1))
    return wired


def _load_sheet(png, unique_id, scope: str, asked: str):
    """(sequence sheet, signature of the request its plan was made from).

    The workflow has the last word: the front-end keeps the sheet there, where
    the user can edit it. The copy on disk serves a workflow that never got it
    back (the page was closed during the run) and the prompts sent by a script -
    those carry no workflow id, so they only find it for the very same request:
    another story sent to the same node must not inherit this one.
    """
    node = _workflow_node(png, unique_id)
    props = (node or {}).get("properties") or {}
    if "cocoSequence" in props:
        return (str(props.get("cocoSequence") or ""),
                str(props.get("cocoSequencePlan") or ""))
    saved = store.SEQUENCES.get(_sheet_key(png, unique_id, scope)) or {}
    if store.workflow_id(png) or saved.get("asked") == asked:
        return str(saved.get("sheet") or ""), str(saved.get("plan") or "")
    return "", ""


def _sheet_key(png, unique_id, scope: str) -> str:
    # A script that only sends the branch of one video sends another graph, so
    # its scope would change: the request tells the stories apart instead.
    return scope if store.workflow_id(png) else "api|%s" % unique_id


def _sequence_videos(graph, unique_id, png) -> set:
    """The videos to write when the node is in sequence mode, else nothing.

    A prompt_N (N >= 2) feeding a node that runs turns it on. So does video 1
    alone when the others are only switched off: that is how video 1 is redone,
    and without this it came back as one prompt for the whole story.
    """
    active = _active_videos(graph, unique_id)
    if any(k >= 2 for k in active):
        return active
    if active and any(k >= 2 for k in _wired_videos(png, unique_id) or ()):
        props = (_workflow_node(png, unique_id) or {}).get("properties") or {}
        _bible, _plan, prompts = _parse_sequence(str(props.get("cocoSequence") or ""))
        if any(k >= 2 for k in prompts):
            return active
    return set()


# { scope: the videos the last result of this node has a prompt for }
_COVERED = {}


def _sequence_preview(head: str, total: int, prompts: dict, active) -> str:
    blocks = []
    for k in range(1, total + 1):
        tag = "" if k in active else " (kept)"
        blocks.append("[VIDEO %d]%s\n%s" % (k, tag, prompts.get(k) or "(no prompt yet)"))
    return head + "\n\n" + "\n\n".join(blocks)


def _target_size(width: int, height: int, size_mode: str):
    """Return the (w, h) the image should be resized to, or None to keep it.

    Megapixel modes scale the image so w*h matches the target while keeping the
    aspect ratio; pixel modes cap the longest side. Images already smaller than
    the target are never upscaled.
    """
    if size_mode in _IMAGE_SIZE_MP:
        target_px = _IMAGE_SIZE_MP[size_mode] * 1_000_000.0
        current_px = float(width * height)
        if current_px <= target_px:
            return None
        scale = (target_px / current_px) ** 0.5
    elif size_mode in _IMAGE_SIZE_PX:
        longest = max(width, height)
        target = _IMAGE_SIZE_PX[size_mode]
        if longest <= target:
            return None
        scale = target / float(longest)
    else:  # "original" or anything unknown
        return None
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _image_to_data_url(image_tensor, size_mode: str = "original") -> str:
    """Convert a ComfyUI IMAGE tensor (B,H,W,C float 0..1) to a PNG data URL.

    ``size_mode`` optionally downscales the image before encoding, which cuts
    the request size and the number of vision tokens the model has to chew on.
    """
    import numpy as np
    from PIL import Image

    # take the first image of the batch
    img = image_tensor[0].detach().cpu().numpy() if hasattr(image_tensor[0], "detach") \
        else np.asarray(image_tensor[0])
    arr = (np.clip(img, 0.0, 1.0) * 255.0).round().astype("uint8")
    pil = Image.fromarray(arr)

    new_size = _target_size(pil.width, pil.height, size_mode)
    if new_size is not None:
        print("[coco] image %dx%d -> %dx%d (%s)"
              % (pil.width, pil.height, new_size[0], new_size[1], size_mode))
        pil = pil.resize(new_size, Image.LANCZOS)

    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:image/png;base64," + b64


def _collect_pictures(images, size_mode: str):
    """Data-URL every connected image, following the socket order.

    The position in the returned list is what the LLM is told the picture is:
    entry 0 is announced as <Picture 1>. Empty sockets are skipped rather than
    counted, so leaving a hole in the middle (image + image_3) still produces
    consecutive labels instead of a gap in the numbering.
    """
    urls = []
    for slot, tensor in enumerate(images, 1):
        if tensor is None:
            continue
        try:
            if len(tensor) > 1:
                print("[coco] image slot %d carries a batch of %d, "
                      "sending its first image" % (slot, len(tensor)))
            urls.append(_image_to_data_url(tensor, size_mode))
        except Exception as e:
            print("[coco] image slot %d could not be encoded: %s" % (slot, e))
    return urls


def _pick_frame_indices(total: int, stride: int, max_frames: int):
    """Which frames of a video batch to send.

    Two knobs, applied in that order: keep one frame out of ``stride``, then thin
    the result down to ``max_frames`` spread over the WHOLE clip - taking the
    first N instead would show the opening seconds and nothing else, which is the
    surest way to make the model invent the rest. 0 sends no frame at all, the
    mode to pick when the writer is a text-only LLM.
    """
    total = int(total)
    max_frames = int(max_frames)
    if total <= 0 or max_frames == 0:
        return []
    idx = list(range(0, total, max(1, int(stride))))
    if max_frames > 0 and len(idx) > max_frames:
        if max_frames == 1:
            return [idx[0]]
        step = (len(idx) - 1) / float(max_frames - 1)
        idx = sorted({idx[int(round(i * step))] for i in range(max_frames)})
    return idx


def _timestamp(frame_index: int, fps: float) -> str:
    """MM:SS.mmm for a frame number, the timestamp shape H3 writes."""
    t = frame_index / float(fps)
    return "%02d:%06.3f" % (int(t // 60), t % 60)


def _video_frames(video, stride: int, max_frames: int):
    """([(frame number, IMAGE of one frame)], total, fps or 0) of a video input.

    An IMAGE batch holds every frame already. A VIDEO (ComfyUI's own Load Video)
    is still a file: only the sampled frames are decoded, each through a short
    cut of the clip, so a long video neither fills the memory nor takes minutes.
    """
    if not hasattr(video, "get_components"):
        total = len(video)
        return ([(i, video[i:i + 1])
                 for i in _pick_frame_indices(total, stride, max_frames)], total, 0.0)
    fps = float(video.get_frame_rate() or 0)
    total = int(video.get_frame_count())
    wanted = _pick_frame_indices(total, stride, max_frames)
    out = []
    for i in wanted if fps > 0 and hasattr(video, "as_trimmed") else []:
        check_cancelled()
        clip = video.as_trimmed(i / fps, 1.5 / fps, False)
        images = clip.get_components().images if clip is not None else []
        if len(images):
            out.append((i, images[:1]))
    if wanted and not out:
        images = video.get_components().images
        total = len(images)
        out = [(i, images[i:i + 1])
               for i in _pick_frame_indices(total, stride, max_frames)]
    return out, total, fps


def _collect_video_frames(video, stride: int, max_frames: int, size_mode: str,
                          fps: float):
    """Sample the connected video into (label, data URL) pairs.

    Lets a vision model actually LOOK at the video instead of guessing its
    content. Returns the pairs, the number of frames of the clip - the manifest
    needs it to say how much was left out - and its frame rate: the one typed on
    the node, or the file's own.
    """
    if video is None:
        return [], 0, fps
    try:
        frames, total, own_fps = _video_frames(video, stride, max_frames)
    except Exception as e:
        print("[coco] the video could not be read: %s" % e)
        return [], 0, fps
    fps = fps if fps and fps > 0 else own_fps
    items = []
    for n, (i, image) in enumerate(frames, 1):
        try:
            url = _image_to_data_url(image, size_mode)
        except Exception as e:
            print("[coco] video frame %d could not be encoded: %s" % (i, e))
            continue
        stamp = " at %s" % _timestamp(i, fps) if fps and fps > 0 else ""
        items.append(("<Video 1> frame %d of %d%s:" % (n, len(frames), stamp), url))
    if items:
        print("[coco] video: %d frames, sending %d (1 out of %d, capped at %d, %s)"
              % (total, len(items), max(1, int(stride)), max_frames, size_mode))
    if len(items) > VIDEO_FRAMES_ADVISED:
        print("[coco] %d frames is above the advised %d: expect a large request "
              "and a big vision-token bill." % (len(items), VIDEO_FRAMES_ADVISED))
    return items, total, fps


def _video_manifest(connected: bool, role: str, sent: int, total: int,
                    fps: float) -> str:
    """State whether the video was actually SEEN, and what it is for.

    The whole point of the video input: the model must never describe a source it
    was not shown. Either it got frames - then it may describe what is ON them
    and nothing else - or it got none, and <Video 1> is a label it designates
    without ever saying what it contains.
    """
    rule = _VIDEO_ROLE_RULES.get(role)
    if not connected and not rule:
        return ""
    if sent > 0:
        span = ("They are evenly spaced over the whole clip (%d frames in total%s)"
                % (total, ", %.3g fps" % fps if fps and fps > 0 else ""))
        seen = (
            "You have been shown %d still frames sampled from it, labelled "
            "\"<Video 1> frame 1 of %d\" and so on. %s, so you have NOT seen what "
            "happens between them: describe only what is visible ON the frames, "
            "and never narrate an action, a cut or a sound you did not see. They "
            "are frames of ONE video, not separate reference pictures - never call "
            "them <Picture N>. These frames are your EVIDENCE, never your "
            "vocabulary: they exist only inside this request, the generator "
            "receives the whole video and knows nothing of your sample. So never "
            "write \"frame N\", never state a frame count or a total, and never put "
            "a \"<Video 1> frame N of M\" label in your output - name the video "
            "<Video 1> and a moment in it by its timestamp or by what happens "
            "there." % (sent, sent, span))
    elif connected:
        seen = ("No frame was sampled from it (the frame count is set to 0), so you "
                "have NOT seen it. Never describe its content: designate it as "
                "<Video 1> and reuse the user's own words about it.")
    else:
        seen = ("It is not wired into this node, so you have NOT seen it. Never "
                "describe its content: designate it as <Video 1> and reuse the "
                "user's own words about it.")
    if rule:
        task_type, definition, retention = rule
        what = ("Declare it in subject_definitions with: \"%s\" %s In "
                "retention_analysis, %s."
                % (definition,
                   "Add \"%s\" to the bracketed task types of summary." % task_type
                   if task_type else "", retention))
    else:
        what = ("Its role was left unset, so infer it from the user's request and "
                "state plainly what the target video keeps from it.")
    return ("[VIDEO INPUT] One video exists and it is labelled <Video 1>. %s %s "
            "Whatever the user did not state and the frames do not show simply is "
            "not yours to invent. If the format you are writing has no reference "
            "labels, carry the same intent in plain words instead of using "
            "<Video 1>." % (seen, what))


def _picture_manifest(count: int) -> str:
    """State how many pictures exist, so the model stops inventing them.

    The cards are full of <Picture N> examples and the model happily copies a
    number it was never given - citing <Picture 3> with a single image attached.
    Counting the sockets is something only the node can do, so it says it out
    loud in the system prompt rather than hoping the model infers it.
    """
    if count <= 0:
        return ("[IMAGE INPUTS] None. No image is connected to this node, so you "
                "have not been shown any picture. Never mention, cite or invent "
                "one: no <Picture N> label may appear in your output, and any "
                "example above that uses such a label is a formatting sample, not "
                "a picture you were given.")
    labels = ", ".join("<Picture %d>" % i for i in range(1, count + 1))
    if count == 1:
        head = "Exactly 1 picture is connected, labelled <Picture 1>."
        rule = "It is the only picture that exists"
    else:
        head = ("Exactly %d pictures are connected, labelled %s, in that order."
                % (count, labels))
        rule = "They are the only pictures that exist"
    # Several angles of one person are one subject, not one per socket: a format
    # using <Subject N> wants "<Subject 1> is the character from <Picture 1> and
    # <Picture 2>", and left unsaid the model dutifully invents a second character.
    same = ("" if count < 2 else
            " Pictures showing the SAME person or object are one single subject: if "
            "the format you are writing uses <Subject N>, define it once as "
            "\"<Subject 1> is the character from <Picture 1> and <Picture 2>\" "
            "instead of creating one subject per picture.")
    return ("[IMAGE INPUTS] %s %s: never cite <Picture %d> or any higher number, "
            "and never invent a picture you were not shown. Labels appearing in "
            "the examples above are formatting samples, not extra pictures.%s"
            % (head, rule, count + 1, same))


def _reference_map_block(text: str) -> str:
    """The reference map, wrapped in the rules for using it; "" when empty.

    RefMod node packs give the VIDEO model its references - characters with
    their looks and voices - after the text is encoded, so the LLM never sees
    them. The map is the list those packs (or the user) write of what is loaded
    and under which label. Its whole value is that the prompt cites the same
    labels for the same things, so the rules are about not renumbering.
    """
    text = (text or "").strip()
    if not text:
        return ""
    return ("[REFERENCE MAP - the references actually loaded in the video model]\n"
            "The text below comes from the workflow and lists the references the "
            "video model really receives, with the label each one carries there. "
            "You were not shown them: this text is all you know about them.\n"
            "- These labels exist and you may cite them even where the [IMAGE "
            "INPUTS], [AUDIO INPUT] or [VIDEO INPUT] lines say nothing was "
            "connected: those lines declare what YOU were shown, this map declares "
            "what the video model holds.\n"
            "- Use every label exactly as written, with exactly the meaning the map "
            "gives it: never renumber one, never swap two, never give a label to "
            "another character, and never invent a label of the same kind that the "
            "map does not list.\n"
            "- When the user names a character, use the label the map binds to that "
            "name, and describe that character as the map does - looks, outfit, "
            "voice - never contradicting it.\n"
            "- If the format you are writing has no place for reference labels, "
            "write none, and use the map only to keep each character's name, look "
            "and voice consistent.\n"
            "[MAP]\n" + text)


def _audio_manifest(connected: bool, role: str) -> str:
    """State that an audio reference exists and what it is for.

    Returns "" when there is nothing to declare, so the nine non-video cards
    never carry a paragraph about a track that does not exist. The negative case
    needs no line: <Audio N> only lives in the full-reference card, which already
    says the label exists solely when the user provides such a source.
    """
    rule = _AUDIO_ROLE_RULES.get(role)
    if not connected and not rule:
        return ""
    where = ("One audio is connected to this node" if connected
             else "One audio track is supplied to the video model further down the "
                  "graph (it is not wired into this node)")
    if rule:
        marker, task_type, meaning = rule
        what = ("Its role is %s: %s. In the full-reference format, declare it in "
                "subject_definitions, add \"%s\" to the bracketed task types of "
                "summary, give it its own retention_analysis line \"<Audio 1>: %s - "
                "...\" with no (Sx) in that section, and state the copy or reference "
                "relationship only in the section matching the audible layer."
                % (marker, meaning, task_type, marker))
    else:
        what = ("Its role was left unset, so infer it from the user's request and "
                "say plainly whether the track is reused or merely referenced.")
    return ("[AUDIO INPUT] %s and it is labelled <Audio 1>. %s If the format you are "
            "writing has no reference labels, carry the same intent in plain words "
            "instead of using <Audio 1>." % (where, what))


class LLMPromptStudio:
    """Generate image/video prompts with a local OpenAI-compatible LLM."""

    CATEGORY = "LLM Prompt Studio"
    FUNCTION = "generate"
    # prompt_2.. come after the three historical outputs, so no saved wire moves.
    # `prompt` is video 1 of a sequence; the front-end shows prompt_N one at a
    # time, as they get wired.
    RETURN_TYPES = ("STRING",) * (3 + MAX_VIDEOS - 1)
    RETURN_NAMES = ("prompt", "raw_response", "story_sheet") + tuple(
        "prompt_%d" % k for k in range(2, MAX_VIDEOS + 1))
    OUTPUT_TOOLTIPS = (
        "The prompt. In a sequence, the prompt of video 1.",
        "The full answer of the LLM, thinking included. For debugging, and for the "
        "Negative prompt node.",
        "The story sheet after the run (story mode).") + tuple(
        "Sequence: the prompt of video %d. Wiring prompt_2 or above to a node "
        "that runs turns sequence mode on: one prompt per wired video, all "
        "consistent with each other." % k for k in range(2, MAX_VIDEOS + 1))

    @classmethod
    def _base_spec(cls):
        spec = {
            "required": {
                # --- connection ---
                "base_url": ("STRING", {
                    "default": "http://localhost:1234/v1",
                    "tooltip": "OpenAI-compatible base URL. LM Studio: "
                               "http://localhost:1234/v1 | vLLM: http://localhost:8000/v1",
                }),
                # Leave empty = automatically use the model loaded at base_url
                # (text-encoder / embedding models are skipped).
                "model": ("STRING", {
                    "default": "",
                    "tooltip": "Every model on the server, loaded or not, chat "
                               "ones on top: pick another and it is loaded on the "
                               "next run. '(auto)' uses the model loaded there; if "
                               "LM Studio has none loaded, the last one that "
                               "answered at this address. 'type a name' takes "
                               "anything the list does not have. 🔄 re-reads the "
                               "list.",
                }),
                # --- target model preset ---
                "target_model": (TEMPLATE_ORDER, {
                    "default": TEMPLATE_ORDER[0],
                    "tooltip": "Which generator the prompt is FOR. Loads its preset "
                               "into the system prompt box.",
                }),
                # --- global directives (apply to EVERY target model) ---
                "global_directives": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Your own global rules added on top of the system "
                               "prompt for EVERY target model (e.g. 'always add "
                               "cinematic lighting', 'avoid text in the image'). "
                               "Stays put when you switch target models.",
                }),
                # --- the LLM system prompt ('card') ---
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "The LLM 'card'. Leave empty to always use the preset "
                               "of the selected target model.",
                }),
                "user_prompt": ("STRING", {
                    "multiline": True,
                    "default": "A lone astronaut discovering a glowing forest on an "
                               "alien planet",
                    "tooltip": "Your message / idea (the chat box).",
                }),
                # --- sampling ---
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01,
                    "tooltip": "1.0 is what Qwen runs its own prompt-rewriting "
                               "checkpoints at, and what Qwen3 publishes for "
                               "writing. Lower it towards 0.6 for a card that "
                               "must follow a rigid format to the letter."}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "top_k": ("INT", {"default": 20, "min": 0, "max": 1000}),
                "min_p": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Min-p sampling: drops tokens below this fraction of the "
                               "top token's probability. 0 = disabled. Try 0.05-0.1 and "
                               "raise top_p to 1.0 to use min_p alone. Does NOT work on a "
                               "vLLM server started with speculative decoding (draft model "
                               "/ n-gram): it answers 400 and generates nothing. Turn "
                               "enable_min_p off there (it keeps your value) and filter "
                               "with top_p / top_k instead."}),
                "repeat_penalty": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01,
                    "tooltip": "Penalises tokens already produced. 1.0 = neutral and "
                               "nothing is sent; enable_repeat_penalty (bottom of the "
                               "node) switches it off without touching this value. "
                               "Neutral is the default because a prompt card asks for "
                               "its own vocabulary repeatedly (positional phrases, a "
                               "fixed closing sentence), and penalising that walks the "
                               "model off the format halfway through."}),
                "max_tokens": ("INT", {"default": 4096, "min": 16, "max": 32768,
                    "tooltip": "Ceiling on the answer, THINKING INCLUDED. A long card "
                               "(Qwen-Image 2.1 asks for 400-500 words, MiniMax H3 for "
                               "a whole structured block) plus a reasoning block does "
                               "not fit in 1024, and the prompt comes back cut off "
                               "mid-sentence."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                                 "control_after_generate": True}),
                # --- thinking / reasoning ---
                "thinking": (THINKING_MODES, {
                    "default": "off (no thinking)",
                    "tooltip": "Reasoning control, translated to what the model "
                               "itself understands. off: no thinking - or its "
                               "lowest level, on the models that cannot stop "
                               "(gpt-oss, Mistral Large 4, NemoChonk). on: "
                               "thinking at the model's usual level. The effort "
                               "levels go to the nearest one the model has: "
                               "Mistral Small 4 and Medium 3.5 only know none and "
                               "high, NemoChonk low, high and max, Qwen4 low, high "
                               "and xhigh, Qwen3.8 low, medium and xhigh. auto: "
                               "nothing is sent, the server decides. The console "
                               "shows what was sent, and a level costs output "
                               "tokens taken from max_tokens.",
                }),
                # --- output cleanup ---
                "strip_before_tag": ("STRING", {
                    "default": "</think>,</mm:think>,[/THINK]",
                    "tooltip": "Everything up to AND including the tag is removed from "
                               "the output. Put SEVERAL tags separated by commas "
                               "(e.g. </think>,</thinking>,</reasoning>); the comma is "
                               "only a separator. Mistral's [/THINK] is always "
                               "included. Empty = keep everything.",
                }),
                # --- conversation memory ---
                "keep_history": ("BOOLEAN", {"default": False,
                    "tooltip": "Multi-turn chat: remember previous turns of this node."}),
                "max_history_turns": ("INT", {"default": 6, "min": 0, "max": 100,
                    "tooltip": "Context memory depth: how many past user+assistant "
                               "turns to keep when keep_history is on (0 = none)."}),
                "reset_history": ("BOOLEAN", {"default": False,
                    "tooltip": "Clear this node's memory before generating."}),
                "timeout": ("INT", {"default": 120, "min": 5, "max": 1800,
                    "tooltip": "Request timeout in seconds."}),
                # --- vision input ---
                "image_analysis_size": (IMAGE_SIZES, {
                    "default": "1 MP",
                    "tooltip": "Downscale the connected image before sending it to the "
                               "vision model. Smaller = faster and fewer vision tokens. "
                               "MP presets keep the aspect ratio; px presets cap the "
                               "longest side. Images already smaller are left as-is.",
                }),
            },
            "optional": {
                "api_key": ("STRING", {"default": "lm-studio",
                    "tooltip": "API key if required (LM Studio: any value; vLLM: your "
                               "--api-key). Leave default if none. A key typed "
                               "here is kept on this computer, for this base_url "
                               "only: the workflow and the images just get "
                               "'(saved key #...)'."}),
                "image": ("IMAGE", {"tooltip": "Optional image for vision models. The "
                                               "LLM is told this one is <Picture 1>. "
                                               "Filling it grows a second socket, and "
                                               "so on: there is no fixed number of "
                                               "reference images."}),
            },
            # prompt + extra_pnginfo: which outputs feed a node that really
            # runs (sequence mode), and the sequence sheet saved in the workflow.
            "hidden": {"unique_id": "UNIQUE_ID", "prompt": "PROMPT",
                       "extra_pnginfo": "EXTRA_PNGINFO"},
        }

        # Extra picture sockets, added after the literal so the block above keeps
        # its shape. They are inputs, not widgets, so they never appear in
        # widgets_values and cannot shift a saved workflow.
        optional = spec["optional"]
        for i in range(2, MAX_PICTURES + 1):
            optional["image_%d" % i] = _picture_socket(i)
        optional["audio"] = ("AUDIO", {
            "tooltip": "Optional audio reference. Connecting it tells the LLM that "
                       "an audio signal exists and is labelled <Audio 1>; what it "
                       "is FOR is set by audio_role. The node does not listen to "
                       "it - it declares it, so the prompt can carry the reuse or "
                       "reference relationship H3 expects."})
        optional["reference_map"] = ("STRING", {"forceInput": True,
            "tooltip": "Optional. Which references the video model really holds "
                       "and under which label - e.g. the reference_map a RefMod "
                       "node outputs, or your own text: '<Subject 1> = Ann, long "
                       "brown hair, low voice; <Audio 1> = Ann's voice'. The LLM is "
                       "told to cite exactly these labels for exactly these "
                       "characters, never renumbering them. Left unconnected, "
                       "nothing changes. Meant for the MiniMax H3 ref and edit "
                       "cards, whose format cites references."})
        optional["video"] = ("IMAGE,VIDEO", {
            "tooltip": "Optional source video: the VIDEO of ComfyUI's own Load "
                       "Video, or the IMAGE batch another loader outputs. Frames "
                       "are sampled from it and shown to the vision model, so the "
                       "prompt can talk about a video it has really seen. Labelled "
                       "<Video 1>; how many frames and what for is set by the "
                       "video_* widgets below."})
        # Kept LAST: widget values are serialized positionally, so a new widget
        # anywhere else would shift saved workflows by one slot. audio_role is
        # appended AFTER no_think_model for the same reason, and the video widgets
        # after both.
        optional["no_think_model"] = ("STRING", {"default": "",
            "tooltip": "No-think override: the model alias called INSTEAD when "
                       "thinking = off. DeepSeek-style servers read a request with "
                       "no thinking field as thinking ON, so naming the non-thinking "
                       "alias is what really turns reasoning off. Empty = auto (a "
                       "DeepSeek model becomes 'deepseek-chat' if the server serves "
                       "it)."})
        optional["audio_role"] = (AUDIO_ROLES, {
            "default": AUDIO_ROLES[0],
            "tooltip": "What the connected audio is FOR, in MiniMax H3's own "
                       "vocabulary. Picking anything but 'none' declares <Audio 1> "
                       "to the LLM even if nothing is wired into the audio socket, "
                       "which is what you want when the track is fed to the video "
                       "model further down the graph."})
        optional["video_stride"] = ("INT", {"default": 4, "min": 1, "max": 9999,
            "tooltip": "Take 1 frame out of N from the connected video. 1 = every "
                       "frame, 4 = one out of four. The result is then thinned down "
                       "to video_max_frames, so this mostly sets WHERE the samples "
                       "come from on a long clip."})
        optional["video_max_frames"] = ("INT", {"default": 8, "min": 0, "max": 999,
            "tooltip": "Hard cap on the frames actually sent, spread over the whole "
                       "clip. 0 = send NO frame: the video is still declared as "
                       "<Video 1> but the LLM never sees it, which is the mode for a "
                       "text-only model. Above ~16 the request gets heavy (roughly "
                       "700 vision tokens per frame at 512 px) - the node warns and "
                       "obeys."})
        optional["video_frame_size"] = (VIDEO_FRAME_SIZES, {
            "default": VIDEO_FRAME_SIZES[0],
            "tooltip": "Longest side each frame is downscaled to before sending. "
                       "Frames go by the dozen, so keep it small: 512 px reads fine, "
                       "256 px is enough to follow an action, 128 px only for "
                       "counting shots."})
        optional["video_fps"] = ("FLOAT", {"default": 0.0, "min": 0.0, "max": 240.0,
            "step": 0.1,
            "tooltip": "Frame rate of the connected video, which gives every "
                       "sampled frame its real timestamp: the model then writes "
                       "'At MM:SS.mmm' on actual times instead of made-up ones. 0 "
                       "= the file's own rate for a VIDEO input; unknown for an "
                       "IMAGE batch, whose frames are then only numbered."})
        optional["video_role"] = (VIDEO_ROLES, {
            "default": VIDEO_ROLES[0],
            "tooltip": "What the video is FOR, in MiniMax H3's own vocabulary. "
                       "Picking anything but 'none' declares <Video 1> to the LLM "
                       "even with nothing wired into the video socket - what you "
                       "want when the clip goes straight to the video model further "
                       "down the graph."})
        # Also kept last for the positional reason above, which is why these two
        # switches sit here instead of next to the sliders they command.
        optional["enable_min_p"] = ("BOOLEAN", {"default": True,
            "label_on": "min_p: on", "label_off": "min_p: off",
            "tooltip": "Master switch for min_p. Off = the field is NEVER sent, "
                       "whatever the slider says, so you can park a value there "
                       "and still talk to a backend that rejects it (a vLLM "
                       "server with speculative decoding answers 400 on it). On = "
                       "sent as soon as the slider is above 0."})
        optional["enable_repeat_penalty"] = ("BOOLEAN", {"default": True,
            "label_on": "repeat penalty: on", "label_off": "repeat penalty: off",
            "tooltip": "Master switch for the repetition penalty. Off = neither "
                       "repetition_penalty (vLLM) nor repeat_penalty (llama.cpp) "
                       "is sent, whatever the slider says. On = sent as soon as "
                       "the slider leaves 1.0, which is the neutral value."})
        optional["unload_after"] = ("BOOLEAN", {"default": False,
            "label_on": "unload model: on", "label_off": "unload model: off",
            "tooltip": "LM Studio only: drop the model from memory as soon as the "
                       "answer is in, so the VRAM is free for the Flux/SDXL model "
                       "further down the graph. Uses LM Studio's own API "
                       "(/api/v1/models/unload, 0.4.0+), which lives next to the "
                       "base_url you typed. The next run loads the model again, so "
                       "leave it off while you iterate on a prompt: reloading costs "
                       "several seconds per run."})
        optional["context_length"] = ("INT", {"default": 0, "min": 0, "max": 1048576,
            "step": 1024,
            "tooltip": "LM Studio only: how many tokens the model reserves when the "
                       "node loads it. 0 = leave LM Studio's own setting alone. This "
                       "is the VRAM knob: the reservation is context_length x "
                       "context_slots and it sits NEXT to the weights, so a 17 GB "
                       "model asking 60k x 4 tokens runs a 24 GB card out of memory "
                       "in the middle of a prompt ('Channel Error' in the LM Studio "
                       "log, {\"error\":\"terminated\"} here). A prompt with a picture "
                       "and a few turns of history fits in ~8k. The size is fixed "
                       "when the model loads, so a copy already in memory at another "
                       "size is unloaded and loaded again."})
        optional["context_slots"] = ("INT", {"default": 0, "min": 0, "max": 64,
            "tooltip": "LM Studio only: how many requests it keeps room for in "
                       "parallel ('parallel'), each one costing a full "
                       "context_length. 0 = leave its own setting alone. ComfyUI "
                       "sends one request at a time, so 1 divides the reservation "
                       "by whatever LM Studio had picked - by 4, with its usual "
                       "default. Works on its own or next to context_length."})
        optional["on_llm_offline"] = (OFFLINE_MODES, {"default": OFFLINE_MODES[0],
            "tooltip": "What the node sends on when the LLM server cannot be "
                       "reached, instead of an error text the image model would "
                       "take for a prompt. 'reuse last prompt': the last prompt "
                       "this node wrote for this target model (kept on disk, so it "
                       "survives a restart). 'pass user_prompt through': your text "
                       "as typed - for when it already is a prompt. 'stop with an "
                       "error': the run stops. Either way the dot on the title "
                       "turns red and the preview says what was sent."})
        optional["story_mode"] = ("BOOLEAN", {"default": False,
            "label_on": "story: on", "label_off": "story: off",
            "tooltip": "For a series of images telling one story. The node keeps "
                       "a sheet (who, wearing what, where, doing what) in "
                       "story_sheet below, and user_prompt becomes a change "
                       "request: 'give her a pink hat', 'put her in a forest'. "
                       "Only what you name changes - clothes and looks stay until "
                       "you say otherwise - and the prompt is rewritten in full "
                       "from the sheet each time. The first run builds the sheet "
                       "from your description. Meant for text-to-image cards. "
                       "While it is on, keep_history is not used: the sheet is "
                       "the memory, and it never runs out of turns."})
        optional["story_sheet"] = ("STRING", {"multiline": True, "default": "",
            "tooltip": "What the story holds so far. Written by the node after "
                       "each run and saved with the workflow; edit it by hand to "
                       "fix what the LLM got wrong, empty it to start a new story."})
        # audio and video go above the pictures, so the picture sockets are the
        # node's last ones: the front-end adds image_9 and up at the very end,
        # which then lands right under image_8. Only sockets move - widgets
        # keep their order, and widgets_values with it. Saved workflows are
        # realigned by name when they are opened (web/, realignWorkflow).
        names = list(optional)
        for key in ("reference_map", "audio", "video"):
            names.remove(key)
            names.insert(names.index("image"), key)
        optional = {k: optional[k] for k in names}
        # Last: the picture sockets the front-end adds beyond the advertised
        # pool are resolved by this dict, not by the block above.
        spec["optional"] = _PictureSlots(optional)
        return spec

    @classmethod
    def INPUT_TYPES(cls):
        spec = cls._base_spec()
        # The settings one rarely touches are folded behind the frontend's
        # "advanced" toggle (the classic canvas: see foldAdvanced in the JS).
        # Folding is drawing only: they are still saved and sent.
        for section in ("required", "optional"):
            block = spec[section]
            for name in _FOLDED:
                if not dict.__contains__(block, name):
                    continue
                entry = block[name]
                opts = dict(entry[1]) if len(entry) > 1 else {}
                opts["advanced"] = True
                block[name] = (entry[0], opts) + tuple(entry[2:])
        # Last of all, so it is the last widget: widgets_values is positional,
        # and optional with a default, so an API prompt without it still runs.
        spec["optional"]["enabled"] = ("BOOLEAN", {"default": True,
            "label_on": "LLM: on", "label_off": "LLM: off - no LLM call",
            "tooltip": "Off: the LLM is never called, and user_prompt goes out "
                       "unchanged as prompt and raw_response (story_sheet as it "
                       "is). In sequence mode, each video gets the prompt of the "
                       "sequence sheet instead, and your text only when the sheet "
                       "has none for it. Unlike Ctrl+B, it outputs text, and it "
                       "can be set from the API."})
        spec["optional"]["rewrite_videos"] = ("STRING", {"default": "",
            "multiline": False,
            "tooltip": "Sequence mode: which videos the LLM rewrites, e.g. \"2\" "
                       "or \"2,3\" or \"2-4\". Empty = every wired video. The "
                       "others keep the prompt of the sequence sheet, word for "
                       "word."})
        return spec

    @classmethod
    def VALIDATE_INPUTS(cls, target_model=None):
        """Let a card saved under an older name through; generate() renames it.
        Naming the input here replaces ComfyUI's own "is it in the list" check,
        so a name nobody knows is still refused. None: it comes from a wire."""
        if target_model is None or current_name(target_model) in TEMPLATES:
            return True
        return "target_model: there is no card named '%s'" % (target_model,)

    # Runs again when the seed changes (control_after_generate); fixed seed =
    # cached, except in the two cases the inputs do not show.
    @classmethod
    def IS_CHANGED(cls, seed=0, unique_id=None, **kwargs):
        graph, png = store.running()
        scope = store.scope(unique_id, png, graph)
        store.recall_result(png, graph, unique_id)
        # The last output was a stand-in. NaN never equals itself.
        if scope in _DEGRADED:
            return float("nan")
        # A video wired since the last run has no prompt yet. One switched off
        # keeps its prompt, so only a video that is NOT covered changes anything.
        videos = _sequence_videos(graph, unique_id, png)
        if not videos:
            _COVERED.pop(scope, None)
            return seed
        covered = _COVERED.setdefault(scope, set())
        covered |= videos
        return "%s, videos %s" % (seed, sorted(covered))

    # ------------------------------------------------------------------ main
    def generate(self, prompt=None, extra_pnginfo=None, unique_id=None, **kw):
        kw["target_model"] = current_name(kw.get("target_model"))
        scope = store.scope(unique_id, extra_pnginfo, prompt)
        # Sequence mode is on when a prompt_N (N >= 2) feeds a node that runs.
        # Otherwise nothing changes: one prompt, the extra outputs empty.
        videos = _sequence_videos(prompt, unique_id, extra_pnginfo)
        try:
            if videos:
                out = self._generate_sequence(videos, scope, unique_id,
                                              extra_pnginfo, kw)
            else:
                out = self._generate_single(_scope=scope, **kw)
        except (LLMError, LLMOffline) as e:
            # The run stops here, with the reason on screen. Handing the message
            # on as a prompt had it drawn by the image model - and kept by the
            # cache, long after the server was back.
            raise RuntimeError(str(e)) from None

        result = tuple(out["result"])
        result += ("",) * (len(self.RETURN_TYPES) - len(result))
        note = {"prompt": result[0], "target_model": kw["target_model"]}
        note.update(out.pop("about", {}))
        more = {str(k): result[k + 1] for k in range(2, MAX_VIDEOS + 1)
                if result[k + 1]}
        if more:
            note["prompts"] = dict({"1": result[0]}, **more)
        store.record_result(extra_pnginfo, prompt, unique_id, note)
        # Lets the page tell a run it has not shown yet from one it has: the
        # workflow may be in another tab when the answer comes.
        out["ui"]["coco_run"] = [{"id": secrets.token_hex(6),
                                  "workflow": store.workflow_id(extra_pnginfo),
                                  "node": str(unique_id)}]
        return {"ui": out["ui"], "result": result}

    def _generate_single(self, base_url, model, target_model, global_directives,
                 system_prompt, user_prompt, temperature, top_p, top_k, min_p,
                 repeat_penalty, max_tokens, seed, thinking, strip_before_tag,
                 keep_history, max_history_turns, reset_history, timeout,
                 image_analysis_size="original",
                 api_key="", image=None, no_think_model="",
                 audio=None, audio_role=AUDIO_ROLES[0], video=None,
                 video_stride=4, video_max_frames=8,
                 video_frame_size=VIDEO_FRAME_SIZES[0], video_fps=0.0,
                 video_role=VIDEO_ROLES[0], enable_min_p=True,
                 enable_repeat_penalty=True, unload_after=False,
                 context_length=0, context_slots=0,
                 on_llm_offline=OFFLINE_MODES[0], story_mode=False,
                 story_sheet="", reference_map="", enabled=True,
                 _scope="", _tail="", _part="", **pictures):
        """One request, one prompt. Sequence mode calls this once per video, with
        its own rules in ``_tail`` and ``_part`` saying what is asked for: "plan"
        (not a prompt: nothing is tidied) or "video"."""

        # 00) LLM switched off (`enabled`): no request at all, the idea
        #    goes through as the prompt. Ctrl+B does not do this - a bypassed
        #    node hands its outputs the first input of the same type, which is
        #    not user_prompt - and there is no Ctrl+B for a workflow driven
        #    through the API.
        if not enabled:
            text = user_prompt or ""
            sheet = (story_sheet or "").strip() if story_mode else ""
            print("[coco] LLM switched off: user_prompt passed through")
            return {"ui": {"text": ["⏻ LLM OFF - user_prompt passed through "
                                    "unchanged\n\n" + text],
                           "llm_disabled": [True]},
                    "result": (text, text, sheet)}

        # 0) the same story request on the same seed, with the sheet the last
        #    run wrote: that run's answer, without asking again (_STORY_MEMO).
        #    Not with a picture or a video connected - what they show is part of
        #    the request and is not in the signature.
        sheet_in = (story_sheet or "").strip() if story_mode else ""
        memo_sig = None
        if story_mode and image is None and video is None and audio is None \
                and not any(v is not None for k, v in pictures.items()
                            if _picture_slot(k)):
            # Every setting that shapes the request; not the sheet, compared
            # apart, nor what only concerns the server (timeout, unloading...).
            memo_sig = store.digest(
                [base_url, model, target_model, global_directives, system_prompt,
                 user_prompt, temperature, top_p, top_k, min_p, enable_min_p,
                 repeat_penalty, enable_repeat_penalty, max_tokens, seed,
                 thinking, strip_before_tag, no_think_model, reference_map,
                 audio_role, video_role])
            hit = _STORY_MEMO.get(_scope)
            if hit and hit[0] == memo_sig and hit[1] == sheet_in:
                return dict(hit[2], ui=dict(hit[2]["ui"]))

        # 0bis) is anybody there? Checked before any picture is encoded or any
        #    lookup spends its own timeout on a server that is off.
        def offline(why):
            return _offline_result(on_llm_offline, _scope, target_model,
                                   user_prompt, base_url, why, sheet_in)

        up, why = reachable(base_url, api_key)
        if not up:
            return offline(why)

        # 1) encode the connected images first: how many there are is a fact the
        #    system prompt has to state, otherwise the model reads <Picture 3> in
        #    a card's example and cites a picture that was never sent. Same idea
        #    for the video, except the fact to state is how much of it was seen.
        #    The sockets past the first are read by name rather than counted:
        #    the front-end keeps adding them, so there is no highest number to
        #    stop at - only the ones that actually arrived, in socket order.
        extra = sorted(((_picture_slot(k), v) for k, v in pictures.items()
                        if _picture_slot(k)), key=lambda kv: kv[0])
        slots = [image] + [v for _, v in extra]
        picture_urls = _collect_pictures(slots, image_analysis_size)
        frames, frame_total, video_fps = _collect_video_frames(
            video, video_stride, video_max_frames, video_frame_size, video_fps)

        # 2) resolve the system prompt (fallback to preset if empty), then add
        #    the asset manifests and the user's global directives so they apply
        #    to every target model.
        sys_prompt = (system_prompt or "").strip() or get_template(target_model)
        sys_prompt += "\n\n" + _picture_manifest(len(picture_urls))
        audio_note = _audio_manifest(audio is not None, audio_role)
        if audio_note:
            sys_prompt += "\n\n" + audio_note
            print("[coco] audio declared as <Audio 1>: %s" % audio_role)
        video_note = _video_manifest(video is not None, video_role, len(frames),
                                     frame_total, video_fps)
        if video_note:
            sys_prompt += "\n\n" + video_note
            print("[coco] video declared as <Video 1>: %s (%d frames sent)"
                  % (video_role, len(frames)))
        ref_note = _reference_map_block(reference_map)
        if ref_note:
            sys_prompt += "\n\n" + ref_note
            print("[coco] reference map declared (%d line(s))"
                  % len([l for l in reference_map.splitlines() if l.strip()]))
        gd = (global_directives or "").strip()
        if gd:
            sys_prompt += ("\n\n[GLOBAL DIRECTIVES - always apply these on top of "
                           "everything above]\n" + gd)

        # 2bis) story mode: the rules and the sheet as it stands go last, so the
        #    layout they ask for is the final word on what to output.
        if story_mode:
            sys_prompt += "\n\n" + _story_block(sheet_in)
        # Sequence mode's own rules, last for the same reason.
        if _tail:
            sys_prompt += "\n\n" + _tail

        # 3) which model to call. "off" may have to call a different one: on
        #    DeepSeek-style servers the reasoning mode is chosen by the name.
        resolved = called = resolve_model(base_url, api_key, model, timeout)
        off = thinking.startswith("off")
        if off:
            called = chat.no_think_model(base_url, api_key, resolved, no_think_model,
                                         timeout)

        # 4) the pictures and frames of the user message. Each label is sent
        #    right BEFORE its own image so the model binds the two: <Picture N>
        #    is the reference label H3 uses in its prompt format, which lets the
        #    LLM cite an exact image instead of "the second one". The video
        #    frames follow the pictures, each one carrying its own position in
        #    the clip, so the model reads them as one timeline rather than as
        #    extra reference images.
        media = []
        for label, url in [("<Picture %d>:" % n, url)
                           for n, url in enumerate(picture_urls, 1)] + frames:
            media += [{"type": "text", "text": label},
                      {"type": "image_url", "image_url": {"url": url}}]
        if picture_urls:
            print("[coco] sending %d picture(s) as <Picture 1>..<Picture %d>"
                  % (len(picture_urls), len(picture_urls)))

        # 5) the past turns, when asked for. Story mode has the sheet for a
        #    memory; old turns next to it would be a second, staler version of
        #    the same facts.
        if reset_history:
            _HISTORY.pop(_scope, None)
        keep_msgs = max(0, int(max_history_turns)) * 2
        keep_history = keep_history and not story_mode
        past = (list(_HISTORY.get(_scope, []))[-keep_msgs:]
                if keep_history and keep_msgs else [])

        # 6) the request. Only the OpenAI fields are always sent: top_k, min_p
        #    and the two penalty spellings are extensions, and a server that
        #    validates its request body answers 400 on the one it does not know.
        #    Sending them only when they actually DO something keeps a strict
        #    backend happy without costing anything - a neutral value is a no-op
        #    on the backends that accept it anyway. The two enable_* switches are
        #    the manual override of that rule: off means never sent, so a tuned
        #    value can stay on the slider while the field itself is kept out of a
        #    request the backend would refuse.
        payload = {
            "model": called,
            "messages": [],
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
            "seed": int(seed),
            "stream": False,
        }
        if int(top_k) > 0:
            payload["top_k"] = int(top_k)
        if enable_min_p and float(min_p) > 0.0:
            payload["min_p"] = float(min_p)
        if enable_repeat_penalty and abs(float(repeat_penalty) - 1.0) > 1e-9:
            payload["repetition_penalty"] = float(repeat_penalty)  # vLLM & co
            payload["repeat_penalty"] = float(repeat_penalty)      # llama.cpp

        def build(how, chunks):
            """The payload for one way of asking to think (thinking.Ask)."""
            text = user_prompt or ""
            if how.suffix:
                text = text.rstrip() + how.suffix
            content = [{"type": "text", "text": text}] + media if media else text
            return dict(payload, messages=[
                {"role": "system", "content": system_content(sys_prompt, how, chunks)}
            ] + past + [{"role": "user", "content": content}])

        # 6bis) load -> prompt -> unload: when the model is to be dropped after
        #    the run it also has to be there before it, so the pair is explicit.
        #    A context size is asked for here too, since it can only be chosen
        #    while loading. Loading a big model can take minutes, far more than
        #    a chat timeout sized for generation, hence the floor of 5 minutes.
        size = max(0, int(context_length)), max(0, int(context_slots))
        if unload_after or any(size):
            load_model(base_url, api_key, called, max(int(timeout), 300), *size)

        # 7) ask. What a server refuses is dropped or said another way (chat.py).
        try:
            result, notes = chat.ask(
                base_url, api_key, called, thinking, build, timeout, size,
                no_think_alias=off and bool((no_think_model or "").strip()))
        except LLMError as e:
            print("[coco]", e)
            raise
        except Exception as e:
            # Gone in the middle of the run? A timeout on a server that still
            # answers is a slow generation, not an offline one - so the server
            # is asked again rather than guessed from e.
            up, why = reachable(base_url, api_key)
            if not up:
                return offline(why)
            reason = getattr(e, "reason", e)
            if isinstance(reason, (TimeoutError, socket.timeout)):
                raise LLMError(
                    "The LLM did not finish within timeout = %d s. A model being "
                    "loaded, a long thinking or a big max_tokens can take more: "
                    "raise timeout in the advanced settings." % int(timeout))
            raise LLMError("The LLM request failed: %s: %s\nAddress: %s"
                           % (type(e).__name__, reason, base_url))

        # 8) extract the text. Some servers keep the reasoning out of content, in
        #    a field of its own. It is never part of the prompt, but it belongs
        #    in raw_response, which is there to show what the LLM really did.
        try:
            choice = result["choices"][0]
            message = choice["message"]
            answer, thoughts = message_texts(message.get("content"))
            thoughts = str(message.get("reasoning_content")
                           or message.get("reasoning") or thoughts or "")
            cut_short = choice.get("finish_reason") == "length"
        except Exception:
            raise LLMError("The LLM server sent an answer of an unknown form:\n"
                           + json.dumps(result)[:1500])
        raw = ("<think>\n%s\n</think>\n\n%s" % (thoughts.strip(), answer)
               if thoughts.strip() else answer)

        cleaned = strip_before_tags(answer, strip_before_tag)
        if (strip_before_tag or "").strip() and never_finished_thinking(cleaned):
            cleaned = ""
        if not cleaned.strip():
            # What a thinking model out of budget returns: a reasoning block and
            # no answer. Saying so beats handing an empty prompt to the image
            # model down the graph.
            why = ("the answer was cut at max_tokens = %d" % int(max_tokens)
                   if cut_short else
                   "the whole answer is a reasoning block" if raw.strip() else
                   "the response carried no text at all")
            raise LLMError(
                "No prompt came back: %s.\nRaise max_tokens, pick a lower thinking "
                "level, or turn thinking off - the reasoning is spent from the "
                "same token budget as the prompt.%s"
                % (why, "\n\nIts last words: ..." + raw.strip()[-300:]
                   if raw.strip() else ""))
        # What is wrong with this very answer, said at every run; the notes are
        # about the settings, and the page shows each of them once.
        warnings = []
        if cut_short:
            warnings.append("The answer was cut at max_tokens = %d: the prompt "
                            "may stop short." % int(max_tokens))

        # 8a) story mode: the answer is a sheet and a prompt. Only the prompt
        #    goes down the graph; the sheet goes back to its widget.
        sheet_out, story_note = sheet_in, ""
        if story_mode:
            new_sheet, story_prompt = _split_story(cleaned)
            if not story_prompt:
                # A sheet and nothing after it: the budget ran out halfway.
                # Sending the sheet on as the prompt would be worse than saying so.
                raise LLMError(
                    "Story mode: the answer has a sheet but no [PROMPT] part%s.\n"
                    "Raise max_tokens - the sheet and the prompt are both written "
                    "from it. The sheet was left as it was."
                    % (" (cut at max_tokens = %d)" % int(max_tokens)
                       if cut_short else ""))
            cleaned = story_prompt
            if new_sheet:
                sheet_out = new_sheet
            else:
                # No [SHEET]/[PROMPT] layout at all: the text is taken as the
                # prompt and the sheet stays, rather than losing the story.
                story_note = ("the answer did not follow the [SHEET]/[PROMPT] "
                              "layout; the sheet was left as it was")
                print("[coco] story mode: " + story_note)

        # 8b) what the target model needs done to the text.
        negative = ""
        keep_boxes = IDEOGRAM4_JSON_CARDS.get(target_model)
        if _part == "plan":
            pass
        elif keep_boxes is not None:
            # Ideogram 4 reads one JSON layout with a fixed key order; a local
            # LLM fences it, pretty-prints it, keeps the aspect_ratio key. Put it
            # back in the trained form - see ideogram4_json.py. An answer with no
            # JSON in it goes on as written: guessing would hide the problem.
            try:
                cleaned, ratio, changes = tidy_caption(cleaned, keep_boxes)
                if ratio:
                    notes.append("Ideogram 4: caption planned for %s - give the "
                                 "latent that aspect ratio" % ratio)
                for change in changes:
                    print("[coco] Ideogram 4: " + change)
            except ValueError as e:
                warnings.append("Ideogram 4: no valid JSON caption in the answer "
                                "(%s); passed on as written." % e)
        elif "lyrics" not in target_model:
            cleaned, negative = split_negative(cleaned)
            if target_model in TAG_CARDS:
                cleaned = escape_parentheses(cleaned)

        # 8c) a real prompt: it is what a later offline run falls back on, and
        #    this model is what "(auto)" may have to go back to.
        remember_model(base_url, resolved)
        if not _part:
            store.LAST_PROMPTS.put("%s|%s" % (_scope, target_model),
                                   {"prompt": cleaned})
            _DEGRADED.discard(_scope)

        # 9) update history (store text turns only)
        if keep_history:
            turn = _HISTORY.setdefault(_scope, [])
            # The idea WITHOUT the /no_think trigger, and the answer without its
            # reasoning block: a thinking block belongs to the turn that produced
            # it, and Qwen's own guidance is to keep it out of the history. It
            # also stops the trigger from piling up in every past turn.
            turn.append({"role": "user", "content": user_prompt})
            turn.append({"role": "assistant", "content": cleaned})
            # keep stored memory bounded to the requested number of turns
            del turn[: max(0, len(turn) - keep_msgs)]

        # 10) the whole prompt is in hand: only NOW may the model go. A run that
        #     failed never gets here, on purpose: it is one you are about to
        #     launch again, and unloading first would make the next try pay a
        #     full reload of the model it never used.
        if unload_after:
            unload_model(base_url, api_key, called, timeout)

        # The preview shows the cleaned prompt (no thinking), and the negative
        # that was taken out of it; raw stays on output 2.
        out = {"ui": {"text": [cleaned + ("\n\nNegative prompt: " + negative
                                          if negative else "")]},
               "result": (cleaned, raw, sheet_out),
               "about": dict({"llm": called},
                             **({"negative": negative} if negative else {}))}
        if notes:
            out["ui"]["llm_note"] = notes
        if warnings:
            out["ui"]["llm_warn"] = warnings
        if story_mode:
            # The front-end writes this back into the story_sheet widget.
            out["ui"]["story_sheet"] = [sheet_out]
            if story_note:
                out["ui"]["story_note"] = [story_note]
            if memo_sig:
                _STORY_MEMO[_scope] = (memo_sig, sheet_out,
                                       dict(out, ui=dict(out["ui"])))
        return out

    # ------------------------------------------------------------ sequence
    def _generate_sequence(self, active, scope, unique_id, png, kw):
        """One prompt per active video (see the sequence mode notes above).

        Every LLM call goes through _generate_single, so pictures, thinking,
        loading and retries behave exactly as for one prompt.
        """
        user_prompt = kw.get("user_prompt") or ""
        target = kw.get("target_model") or ""
        story = (kw.get("story_sheet") or "").strip() if kw.get("story_mode") else ""
        if kw.get("story_mode"):
            print("[coco] sequence mode: story mode is not used, the sequence "
                  "sheet is the memory")

        asked = store.digest([user_prompt, target, kw.get("system_prompt"),
                              kw.get("global_directives"), kw.get("reference_map")])
        sheet_in, planned = _load_sheet(png, unique_id, scope, asked)
        bible, plan, prompts = _parse_sequence(sheet_in)
        # How many videos? The active ones, plus those already written that are
        # still wired: switching a video off does not take it out of the story,
        # pulling its wire does. A plan line is no proof of a video: small models
        # like to add "one more", and each run used to believe them.
        wired = _wired_videos(png, unique_id)
        written = {k for k in prompts if wired is None or k in wired}
        total = min(MAX_VIDEOS, max(active | written))
        plan = {k: v for k, v in plan.items() if k <= total}
        prompts = {k: v for k, v in prompts.items() if k <= total}
        active = sorted(k for k in active if k <= total)
        print("[coco] sequence of %d video(s); writing %s"
              % (total, ", ".join(map(str, active))))

        notes, warnings, about = [], [], {}

        def result(texts, raw, preview, ui_extra):
            res = [texts.get(1, ""), raw, story] + [
                texts.get(k, "") for k in range(2, MAX_VIDEOS + 1)]
            ui = {"text": [preview], "sequence_videos": active}
            if notes:
                ui["llm_note"] = notes
            if warnings:
                ui["llm_warn"] = warnings
            ui.update(ui_extra)
            return {"ui": ui, "result": tuple(res), "about": about}

        def typed_text():
            # The user's own words per video, when they name the videos.
            parts = _split_by_video(user_prompt)
            return {k: (parts.get(k, "") if parts else user_prompt)
                    for k in range(1, total + 1)}

        # LLM switched off: the prompts of the sheet, so the windows / clips
        # can be redone without the LLM; the user's text (cut per video when it
        # names them) only for a video the sheet has no prompt for yet.
        if not kw.get("enabled", True):
            typed = typed_text()
            texts = {k: prompts.get(k) or typed.get(k, "")
                     for k in range(1, total + 1)}
            mine = [k for k in range(1, total + 1) if not prompts.get(k)]
            head = "⏻ LLM OFF - prompts of the sequence sheet" + (
                " (your text for video %s)" % ", ".join(map(str, mine))
                if mine else "")
            return result(texts, user_prompt,
                          _sequence_preview(head, total, texts, []),
                          {"llm_disabled": [True]})

        # Only some videos rewritten: the others come from the sheet. A video
        # with no prompt in the sheet yet is written anyway, or it would be
        # sent out empty.
        wanted = _video_list(kw.get("rewrite_videos"))
        if wanted:
            active = [k for k in active if k in wanted or not prompts.get(k)]
            if not active:
                head = ("🎬 Sequence of %d videos - nothing rewritten: "
                        "rewrite_videos (%s) names no wired video"
                        % (total, kw.get("rewrite_videos")))
                print("[coco] " + head)
                return result(prompts, head,
                              _sequence_preview(head, total, prompts, []), {})

        base_url, api_key = kw.get("base_url"), kw.get("api_key") or ""
        mode = kw.get("on_llm_offline") or OFFLINE_MODES[0]

        def offline(why):
            head = "[LLM OFFLINE] %s is unreachable (%s)" % (base_url, why)
            if mode.startswith("stop"):
                raise LLMOffline(head)
            if mode.startswith("pass"):
                texts, note = typed_text(), "user_prompt passed through unchanged"
            else:
                missing = [k for k in active if not prompts.get(k)]
                if missing:
                    raise LLMOffline(
                        head + "\nThe sequence sheet has no earlier prompt for "
                        "video %s to reuse: run it once with the LLM up, or set "
                        "on_llm_offline to pass the user_prompt through."
                        % ", ".join(map(str, missing)))
                texts, note = prompts, "reused the prompts of the sequence sheet"
            _DEGRADED.add(scope)
            msg = "%s - %s" % (head, note)
            print(msg)
            return result(texts, msg,
                          _sequence_preview("⚠ LLM OFFLINE - " + note, total,
                                            texts, active),
                          {"llm_offline": [msg]})

        up, why = reachable(base_url, api_key)
        if not up:
            return offline(why)

        sub = dict(kw, story_mode=False, keep_history=False, reset_history=False,
                   enabled=True, on_llm_offline="stop with an error",
                   unload_after=False)
        sub.pop("rewrite_videos", None)

        def ask(part, what, **over):
            check_cancelled()
            try:
                out = self._generate_single(_part=part, **dict(sub, **over))
            except LLMError as e:
                raise LLMError("Sequence mode, %s: %s" % (what, e)) from None
            about.update({k: v for k, v in out["about"].items() if k == "llm"})
            for note in out["ui"].get("llm_note", []):
                if note not in notes:
                    notes.append(note)
            warnings.extend("%s: %s" % (what, w)
                            for w in out["ui"].get("llm_warn", []))
            return out["result"][0], out["result"][1]

        raws = []
        new_prompts = dict(prompts)
        try:
            # 1) the plan: only when there is none yet, or the request changed.
            #    The signature is kept with the sheet, so redoing one video after
            #    a restart does not pay for a new plan of the whole story.
            signature = store.digest([asked, total])
            if (not bible or any(k not in plan for k in range(1, total + 1))
                    or planned != signature):
                text, raw = ask("plan", "the plan",
                                system_prompt="You plan a sequence of videos for %s."
                                              % target,
                                _tail=_plan_block(total, target, bible, plan))
                new_bible, new_plan, _ = _parse_sequence(text)
                if not new_plan:
                    raise LLMError(
                        "Sequence mode: the plan came back without its [PLAN] part. "
                        "Raise max_tokens (the plan of every video is written from "
                        "it) or lower the thinking level.\n\n" + raw[:1500])
                bible = new_bible or bible
                plan.update({k: v for k, v in new_plan.items() if k <= total})
                raws.append("[PLAN]\n" + raw)

            # 2) one call per active video, in order, so each one starts from the
            #    prompt just written before it.
            for i, k in enumerate(active):
                prev = new_prompts.get(k - 1)
                nxt = new_prompts.get(k + 1) if (k + 1) not in active else None
                line = plan.get(k) or ("(the plan has no line for this video: "
                                       "continue the story naturally)")
                text, raw = ask(
                    "video", "video %d" % k,
                    user_prompt="Write the prompt for VIDEO %d: %s" % (k, line),
                    _tail=_write_block(k, total, bible, plan, prev, nxt, user_prompt),
                    unload_after=(bool(kw.get("unload_after"))
                                  and i == len(active) - 1))
                new_prompts[k] = _clean_video_prompt(text, k)
                raws.append("[VIDEO %d]\n%s" % (k, raw))
        except LLMOffline:
            return offline("gone in the middle of the run")

        prompts = new_prompts
        sheet = _build_sequence(bible, plan, prompts)
        store.SEQUENCES.put(_sheet_key(png, unique_id, scope),
                            {"sheet": sheet, "plan": signature, "asked": asked})
        _DEGRADED.discard(scope)
        kept = [k for k in range(1, total + 1) if k not in active]
        head = "🎬 Sequence of %d videos - written now: %s%s" % (
            total, ", ".join(map(str, active)),
            " - kept: " + ", ".join(map(str, kept)) if kept else "")
        return result(prompts, "\n\n".join(raws),
                      _sequence_preview(head, total, prompts, active),
                      {"sequence_sheet": [sheet], "sequence_plan": [signature]})


# Settings one rarely touches, folded away on the node (INPUT_TYPES).
_FOLDED = (
    "top_p", "top_k", "min_p", "enable_min_p", "repeat_penalty",
    "enable_repeat_penalty", "strip_before_tag", "max_history_turns",
    "reset_history", "timeout", "image_analysis_size", "api_key",
    "no_think_model", "audio_role", "video_stride", "video_max_frames",
    "video_frame_size", "video_fps", "video_role", "unload_after",
    "context_length", "context_slots", "on_llm_offline",
)


NODE_CLASS_MAPPINGS = {"LLMPromptStudio": LLMPromptStudio}
NODE_DISPLAY_NAME_MAPPINGS = {"LLMPromptStudio": "coco"}
