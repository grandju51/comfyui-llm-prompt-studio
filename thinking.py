# -*- coding: utf-8 -*-
"""
Thinking on, off, or how much: what to send to get it, model by model.

There is no standard for this. Every family has its own switch, several servers
read only one of the places it can be written in, and none politely ignores a
value it does not know: Qwen3.8 answers HTTP 500 to reasoning_effort "high", a
Mistral on vLLM refuses any request that carries chat_template_kwargs. So the
widget's choice is translated here, for the model at hand, and chat.py sends
the result - and asks again another way when a server refuses it.

Where the rules come from: the model cards and chat templates of each family,
vLLM's request validation, and for LM Studio what its own API says of each
model (/api/v1/models, capabilities.reasoning).
"""

import re

# The first three entries keep their exact spelling: a saved workflow stores the
# LABEL a combo shows, so renaming one would silently reset the widget.
THINKING_MODES = [
    "auto",
    "off (no thinking)",
    "on (force thinking)",
    "on - low effort",
    "on - medium effort",
    "on - high effort",
    "on - xhigh effort",
]
_LEVEL_OF = {
    "on - low effort": "low",
    "on - medium effort": "medium",
    "on - high effort": "high",
    "on - xhigh effort": "xhigh",
}


def wanted(mode: str) -> str:
    """The widget's label -> "" (say nothing), "off", "on" or a level."""
    mode = mode or ""
    if mode.startswith("off"):
        return "off"
    if mode.startswith("on"):
        return _LEVEL_OF.get(mode, "on")
    return ""


# ------------------------------------------------------------------- families
# (family, what its names look like), first match wins. Names are compared in
# lower case with "_" and spaces turned into "-".
_FAMILIES = [
    # The dot matters: "qwen3.8-27b" is the new family, "qwen3-8b" is a Qwen3.
    ("qwen4", r"qwen-?4(?![\db])"),
    ("qwen3.8", r"qwen-?3\.8|flash-next"),
    ("deepseek", r"deepseek"),
    ("qwen3.5", r"qwen-?3\.\d"),
    # Only the first Qwen3 (April 2025) think or not on demand. The later ones
    # are sold as two separate models, or never think.
    ("qwen3 fixed", r"qwen-?3(?=.*(?:instruct|thinking|coder|2507|vl|next|omni))"),
    ("qwen3", r"qwen-?3(?!b)"),
    ("no dial", r"qwen|qwq"),
    ("glm-4.5", r"glm-?4[.-][56](?!\d)"),
    ("no dial", r"glm|minimax|kimi"),
    ("gpt-oss", r"gpt-oss"),
    # Mistral AI. "mistral" alone, last, is a model this file has not met yet.
    ("nemochonk", r"nemochonk|mistral-(?:5|nano|flash)(?!\d)"),
    ("mistral large 4", r"mistral-large-(?:4(?!\d)|26\d\d)"),
    ("mistral small 4", r"mistral-small-(?:4(?!\d)|26\d\d)|mistral-medium-3[.-]5"
                        r"|leanstral-1[.-]5"),
    ("mistral prompted", r"magistral|ministral.*reasoning"),
    ("mistral silent", r"mixtral|mathstral|codestral|devstral|pixtral|voxtral"
                       r"|ministral|mistral-nemo|mistral-\d+b"
                       r"|mistral-(?:small|medium|large)-(?:[123](?!\d)|\d\db)"
                       r"|mistral-(?:small|medium|large|saba).*-2[0-5]\d\d"),
    ("mistral", r"mistral|leanstral"),
    ("gemma4", r"gemma-?4"),
    # Read the OpenAI-style reasoning_effort without being gpt-oss.
    ("openai", r"gpt-|phi-?[34]|grok|(?:^|[/(-])o[134](?:-|$)"),
    # No thinking mode, or one driven by something this node does not send.
    ("other", r"gemma|llama|nemotron|granite|command-|gemini|claude|phi-"),
]
_FAMILIES = [(name, re.compile(rx)) for name, rx in _FAMILIES]

# LM Studio tells the architecture of the file, which survives any renaming.
_ARCHITECTURES = [
    ("qwen4", "qwen4"), ("qwen35", "qwen3.5"), ("qwen3vl", "qwen3 fixed"),
    ("qwen3next", "qwen3 fixed"), ("qwen3", "qwen3"), ("qwen", "no dial"),
    ("deepseek", "deepseek"), ("glm", "no dial"), ("minimax", "no dial"),
    ("gpt-oss", "gpt-oss"), ("gpt_oss", "gpt-oss"), ("mistral", "mistral"),
    ("gemma4", "gemma4"), ("gemma", "other"), ("llama", "other"),
]

# The families driven by Mistral's own reasoning_effort, and the value for each
# wish. Several values = tried in that order until the server takes one.
#   Small 4, Medium 3.5, Leanstral 1.5: none or high, and none by default.
#   Large 4: low, medium, high (default). It cannot stop thinking.
#   NemoChonk (Mistral 5 preview): low, high (default), max. Cannot stop either.
_MISTRAL_EFFORT = {
    "mistral small 4": {"off": ["none"], "low": ["high"], "medium": ["high"],
                        "high": ["high"], "xhigh": ["high"]},
    "mistral large 4": {"off": ["low"], "low": ["low"], "medium": ["medium"],
                        "high": ["high"], "xhigh": ["high"]},
    "nemochonk": {"off": ["low"], "low": ["low"], "medium": ["high"],
                  "high": ["high"], "xhigh": ["max"]},
    "mistral": {"off": ["none", "low"], "low": ["low", "high"],
                "medium": ["medium", "high"], "high": ["high"],
                "xhigh": ["max", "high"]},
}
MISTRALS = set(_MISTRAL_EFFORT) | {"mistral prompted", "mistral silent"}

# The other effort ladders.
_EFFORT = {
    # xhigh, high (default) and low: medium is not a rung.
    "qwen4": {"low": "low", "medium": "high", "high": "high", "xhigh": "xhigh"},
    # low, medium and xhigh (default): "high" is the one that answers 500.
    "qwen3.8": {"low": "low", "medium": "medium", "high": "xhigh",
                "xhigh": "xhigh"},
    # The OpenAI schema: everything above the top rung folds back onto it.
    "openai": {"low": "low", "medium": "medium", "high": "high", "xhigh": "high"},
}
_EFFORT["gpt-oss"] = _EFFORT["deepseek"] = _EFFORT[""] = _EFFORT["openai"]
# Qwen3.x before 3.8 has no level at all: its depth is a token CAP on the
# thinking block, read from chat_template_kwargs by the templates that implement
# it. One that does not know the name ignores it.
_QWEN3_BUDGET = {"low": 1024, "medium": 4096, "high": 16384, "xhigh": 32768}

# Magistral and the Ministral 3 Reasoning models have no switch: they think when
# the system prompt tells them how. This is Mistral's own wording, minus its
# sentence about Markdown and LaTeX, which would fight the prompt card.
_VOICE_BEFORE = (
    "First draft your thinking process (inner monologue) until you arrive at a "
    "response. Then write the response exactly as the instructions above ask."
    "\n\nYour thinking process must follow the template below:")
_VOICE = ("Your thoughts or/and draft, like working through an exercise on scratch "
          "paper. Be as casual and as long as you want until you are confident to "
          "generate the response to the user.")
_VOICE_AFTER = "Here, provide a self-contained response."


def _find(name: str) -> str:
    low = re.sub(r"[_\s]+", "-", (name or "").lower())
    return next((family for family, rx in _FAMILIES if rx.search(low)), "")


def family_of(model) -> str:
    """The family of a llm_server.Model, "" when nothing tells.

    Read from the model's name, then from the last part of the path the server
    loaded, then from the whole path ("mistralai/..."), then from LM Studio's
    architecture.
    """
    for name in model.names:
        family = _find(name)
        if family:
            return family
    return next((family for prefix, family in _ARCHITECTURES
                 if model.arch.startswith(prefix)), "")


class Ask:
    """What to add to a request so that the model thinks as asked.

    efforts   values for reasoning_effort, best first; [] = field not sent
    template  chat_template_kwargs, for the servers that read them
    mirror    also write the effort in the template kwargs, which is where
              llama.cpp and some vLLM templates look for it
    extra     other top-level fields
    suffix    soft switch added at the end of the user's message
    voice     tell the model how to think in the system prompt
    notes     what the user should know: a level that does not exist here...
    """

    def __init__(self, family=""):
        self.family = family
        self.efforts, self.template, self.extra = [], {}, {}
        self.mirror, self.suffix, self.voice = True, "", False
        self.notes = []

    def fields(self, effort) -> dict:
        """The payload additions, for one value of the effort (None: none)."""
        out = dict(self.extra)
        template = dict(self.template)
        if effort:
            out["reasoning_effort"] = effort
            if self.mirror:
                template["reasoning_effort"] = effort
        if template:
            out["chat_template_kwargs"] = template
        return out


def plan(model, mode: str) -> Ask:
    """How to ask ``model`` (llm_server.Model) for the widget's ``mode``."""
    want = wanted(mode)
    family = family_of(model)
    ask = Ask(family)
    if not want:
        return ask                   # auto: the server's own default
    if model.kind == "lmstudio" and model.options:
        return _plan_lmstudio(ask, model, want)
    if family in MISTRALS:
        return _plan_mistral(ask, model, want)
    if model.kind == "lmstudio" and model.options is not None:
        if want != "off":
            ask.notes.append("LM Studio knows no thinking mode for this model")
        return ask

    # chat template switches, sent together: a template only reads the name it
    # knows (enable_thinking for Qwen, GLM and Gemma 4; thinking for DeepSeek).
    on = want != "off"
    ask.template = {"enable_thinking": on, "thinking": on}
    level = want if want not in ("on", "off") else ""

    if model.kind == "lmstudio" and not on:
        # An LM Studio that does not detail its models. It ignores
        # chat_template_kwargs; "none" is its off switch.
        ask.efforts = ["none"]

    if family == "deepseek":
        # Its servers read a request that says nothing as "thinking ON", and its
        # proxies take an Anthropic-style block.
        ask.extra["thinking"] = {"type": "enabled" if on else "disabled"}
    elif family == "gpt-oss" and not on:
        ask.efforts = ["low"]
        ask.notes.append("gpt-oss cannot stop thinking: asked for its lowest "
                         "level, low")
    # The soft switch: a word the template looks for at the end of the message.
    # A template that does not implement it leaves the word inside the idea. An
    # UNKNOWN name keeps it on purpose: a renamed file is more often a Qwen3 than
    # not, and it is the only lever left on a server that hands
    # chat_template_kwargs to nobody.
    elif family in ("qwen3", ""):
        ask.suffix = " /think" if on else " /no_think"
    elif family == "glm-4.5" and not on:
        ask.suffix = " /nothink"

    if level:
        if family in ("qwen3", "qwen3.5"):
            ask.template["thinking_budget"] = _QWEN3_BUDGET[level]
            ask.notes.append("this Qwen has no thinking levels: thinking is on, "
                             "capped at %d tokens if its template can do it"
                             % _QWEN3_BUDGET[level])
        elif family in _EFFORT:
            effort = _EFFORT[family][level]
            ask.efforts = [effort]
            if effort != level:
                ask.notes.append("%s has no level '%s': asked for %s"
                                 % (family or "this model", level, effort))
        else:
            ask.notes.append("this model has no thinking levels")
    return ask


def _plan_mistral(ask: Ask, model, want: str) -> Ask:
    family = ask.family
    if family == "mistral silent":
        if want != "off":
            ask.notes.append("this Mistral has no thinking mode")
        return ask
    if family == "mistral prompted":
        ask.voice = want != "off"
        if want not in ("on", "off"):
            ask.notes.append("this Mistral has no thinking levels: thinking is "
                             "just on")
        return ask
    # vLLM refuses chat_template_kwargs with a Mistral tokenizer, and passes the
    # top-level field on by itself. llama.cpp only looks in the kwargs.
    ask.mirror = model.kind != "vllm"
    ask.efforts = list(_MISTRAL_EFFORT[family]["high" if want == "on" else want])
    if family != "mistral":
        effort = ask.efforts[0]
        if want == "off" and effort != "none":
            ask.notes.append("this Mistral cannot stop thinking: asked for its "
                             "lowest level, %s" % effort)
        elif want not in ("on", "off") and effort != want:
            ask.notes.append("this Mistral has no level '%s': asked for %s"
                             % (want, effort))
    return ask


def _plan_lmstudio(ask: Ask, model, want: str) -> Ask:
    """LM Studio says what this very model can do: no need to guess."""
    ask.mirror = False
    levels = [o for o in ("low", "medium", "high") if o in model.options]
    if want == "off":
        if "off" in model.options:
            ask.efforts = ["none"]
            ask.template = {"enable_thinking": False}
        elif levels:
            ask.efforts = [levels[0]]
            ask.notes.append("this model cannot stop thinking: asked for its "
                             "lowest level, %s" % levels[0])
        else:
            ask.notes.append("this model always thinks: LM Studio has no way to "
                             "turn it off")
        return ask
    ask.template = {"enable_thinking": True}
    if want == "on" or not levels:
        if want != "on":
            ask.notes.append("LM Studio has no thinking levels for this model: "
                             "thinking is just on")
        if model.default == "off":
            ask.efforts = [levels[-1] if levels else "high"]
        return ask
    rungs = ("low", "medium", "high", "xhigh")
    above = [o for o in rungs[rungs.index(want):] if o in levels]
    ask.efforts = [above[0] if above else levels[-1]]
    if ask.efforts[0] != want:
        ask.notes.append("this model has no level '%s' in LM Studio: asked for %s"
                         % (want, ask.efforts[0]))
    return ask


def system_content(text: str, ask: Ask, chunks: bool):
    """The system message, with Mistral's thinking instructions if needed.

    ``chunks``: vLLM's Mistral tokenizer does not read [THINK] out of a text, it
    wants the example handed over as a "thinking" part.
    """
    if not ask.voice:
        return text
    before = text.rstrip() + "\n\n" + _VOICE_BEFORE
    if not chunks:
        return before + "[THINK]" + _VOICE + "[/THINK]" + _VOICE_AFTER
    return [{"type": "text", "text": before},
            {"type": "thinking", "thinking": _VOICE, "closed": True},
            {"type": "text", "text": _VOICE_AFTER}]


# ------------------------------------------------------------- reading answers
def message_texts(content):
    """(answer, thinking) of a message's content: a plain text, or the list of
    parts Mistral's own API sends when the model has been thinking."""
    if isinstance(content, str):
        return content, ""
    text, thoughts = [], []
    for part in content if isinstance(content, list) else []:
        if isinstance(part, str):
            text.append(part)
        elif isinstance(part, dict) and part.get("type") == "thinking":
            inner = part.get("thinking")
            thoughts.append(inner if isinstance(inner, str)
                            else message_texts(inner)[0])
        elif isinstance(part, dict) and isinstance(part.get("text"), str):
            text.append(part["text"])
    return "".join(text), "".join(thoughts)


def strip_before_tags(text: str, tags_csv: str) -> str:
    """Remove everything up to AND including the LATEST-occurring of the tags.

    Multiple tags may be given comma-separated; the comma is only a separator
    (it never counts as part of a tag). Whichever tag ends furthest into the
    text defines the cut point, so any reasoning block is removed regardless of
    which closing tag the model used. Mistral's [/THINK] is always one of them:
    the workflows saved before it existed do not list it. An empty box still
    means "keep everything".
    """
    tags = [t.strip() for t in (tags_csv or "").split(",") if t.strip()]
    if not tags:
        return text
    cut = max(text.rfind(t) + len(t) if t in text else -1
              for t in tags + ["[/THINK]"])
    return text if cut == -1 else text[cut:].lstrip()


_OPENED = re.compile(r"\s*(?:<(?:mm:)?think(?:ing)?>|\[THINK\])", re.I)


def never_finished_thinking(text: str) -> bool:
    """The answer opens a thinking block and stops inside it: with no closing
    tag to cut at, the thoughts would pass for the prompt."""
    return bool(_OPENED.match(text or ""))
