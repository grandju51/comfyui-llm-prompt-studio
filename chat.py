# -*- coding: utf-8 -*-
"""
Asking the LLM server for a prompt, and asking again when it refuses the form
of the question.

A server that validates its requests answers 400 (or 500, when it is the chat
template that objects) to the first field or value it does not know, and writes
nothing at all. Its message nearly always names the culprit, so only that is
changed and the rest of the settings stay: dropping them all, as this node used
to do, quietly cost the thinking setting every time a server disliked min_p.
"""

import json
import time
import urllib.error

from . import store
from .llm_server import (
    Model, describe, endpoint, error_body, list_models, load_model, post_json,
)
from .thinking import MISTRALS, plan, wanted


class LLMError(RuntimeError):
    """The server answered, but not with a prompt."""


class LLMOffline(RuntimeError):
    """Nothing answers at the address."""


# Everything here is an extension to the OpenAI chat schema.
EXTENSION_FIELDS = ("top_k", "min_p", "repetition_penalty", "repeat_penalty",
                    "chat_template_kwargs", "thinking", "reasoning_effort")
# How an error message names each of them, when not by its own name.
_ALSO_CALLED = {"chat_template_kwargs": ("chat_template", "chat template kwargs"),
                "reasoning_effort": ("reasoning effort",)}
_THINKING_FIELDS = {"chat_template_kwargs", "thinking", "reasoning_effort"}
# One setting, two names: vLLM's and llama.cpp's.
_PENALTIES = {"repetition_penalty", "repeat_penalty"}

# What a server says when the model exists but is not in memory. LM Studio
# answers 404 with this wording; the phrases are matched rather than the code
# alone so a 404 from a wrong base_url is not mistaken for a model to load.
_UNLOADED_HINTS = ("model_not_found", "no models loaded", "is not loaded",
                   "not loaded", "model not found", "no model loaded")

# What a server turned out to refuse, so the next runs do not ask twice.
# { (base_url, model): {"at": time, "mistral": bool, "drop": {field: why},
#                       "effort": {wish: accepted value or None}} }
_LEARNED = {}
_LEARNED_TTL = 600


def _named(field: str, message: str) -> bool:
    return any(n in message for n in (field,) + _ALSO_CALLED.get(field, ()))


def _short(text: str, size: int = 1500) -> str:
    text = (text or "").strip()
    return text if len(text) <= size else text[:size] + " [...]"


def carried_error(result) -> str:
    """The error text a 200 response carries instead of a completion, if any."""
    if not isinstance(result, dict) or "choices" in result:
        return ""
    err = result.get("error")
    if isinstance(err, dict):
        err = err.get("message") or json.dumps(err)
    return str(err or "")


def _http_message(code: int, url: str, body: str, base_url: str, api_key) -> str:
    text = "The LLM server answered HTTP %s on %s\n%s" % (code, url, _short(body))
    if code in (401, 403):
        if store.key_is_missing(base_url, api_key):
            text += ("\n\nThis node has no API key for this address: the one in its "
                     "box was typed for another address, or on another computer. "
                     "Type it again in api_key (advanced settings).")
        else:
            text += ("\n\nThe server refuses the API key. Type the right one in "
                     "api_key (advanced settings): it is kept on this computer, "
                     "for this address only, and never written into images.")
    elif code == 404:
        text += ("\n\nCheck base_url (LM Studio: http://localhost:1234/v1, vLLM: "
                 "http://localhost:8000/v1) and the model name.")
    return text


# --- "no think" by another name ---------------------------------------------
# DeepSeek's servers choose the reasoning mode by the model's name:
# deepseek-chat is the non-thinking twin of the reasoner.
_DEEPSEEK_NO_THINK_ALIAS = "deepseek-chat"


def no_think_model(base_url: str, api_key, model: str, override: str,
                   timeout: float) -> str:
    """Return the model to call when thinking is off.

    ``override`` (the no_think_model widget) always wins. Otherwise a DeepSeek
    model is switched to its non-thinking twin - but ONLY if the server really
    serves that alias: a local GGUF loaded as "deepseek-v3.2" has no such name
    and renaming it blindly would turn every run into a 404.
    """
    override = (override or "").strip()
    if override:
        return override
    low = model.strip().lower()
    if "deepseek" not in low or low == _DEEPSEEK_NO_THINK_ALIAS:
        return model
    try:
        served = {str(m).strip().lower()
                  for m in list_models(base_url, api_key, min(timeout, 15))}
    except Exception as e:
        print("[coco] no-think alias lookup failed:", e)
        return model
    if _DEEPSEEK_NO_THINK_ALIAS in served:
        print("[coco] no think: %s -> %s" % (model, _DEEPSEEK_NO_THINK_ALIAS))
        return _DEEPSEEK_NO_THINK_ALIAS
    return model


def ask(base_url: str, api_key, model: str, mode: str, build, timeout: float,
        load_size=(0, 0), no_think_alias: bool = False):
    """Send the request; returns (the server's answer, notes for the user).

    ``build(ask, chunks)`` gives the payload without its thinking fields, for a
    thinking plan (see thinking.py). Raises LLMError when the server refuses it
    for good; an address that does not answer raises what urllib raised.
    """
    url = endpoint(base_url, "/chat/completions")
    want = wanted(mode)
    # Only the thinking switches depend on what the model is.
    what = describe(base_url, api_key, model, timeout) if want else Model(model)

    known = _LEARNED.get((base_url, model))
    if not known or time.time() - known["at"] > _LEARNED_TTL:
        known = {"at": 0, "mistral": False, "drop": {}, "effort": {}}
    is_mistral, drop = known["mistral"], dict(known["drop"])

    def make_plan(first=None):
        """The plan, starting at the effort value accepted last time."""
        target = what
        if is_mistral:
            # The server gave it away; the name did not (see below).
            target = Model("mistral", kind="vllm")
        made = plan(target, mode)
        if no_think_alias:
            # A model picked for not thinking: the plain switches are enough.
            made.extra["thinking"], made.suffix = {"type": "disabled"}, ""
        made.wished = made.efforts[0] if made.efforts else None
        if first in made.efforts:
            made.efforts = made.efforts[made.efforts.index(first):]
        elif want in known["effort"] and first is None:
            made.efforts = []
        return made

    how = make_plan(known["effort"].get(want))
    efforts = list(how.efforts)
    chunks = what.kind == "vllm" or is_mistral
    blunt, learned, loaded, first_error = {}, False, False, ""

    while True:
        payload = build(how, chunks)
        payload.update(how.fields(efforts[0] if efforts else None))
        for field in list(drop) + list(blunt):
            payload.pop(field, None)
        try:
            result = post_json(url, payload, api_key, timeout)
        except urllib.error.HTTPError as e:
            body, code = error_body(e), e.code
        else:
            carried = carried_error(result)
            if carried:
                raise LLMError(
                    "%s answered with an error instead of a prompt:\n%s\n\nA "
                    "server that does not serve that address answers exactly "
                    "this - check base_url: LM Studio's OpenAI API is "
                    "http://localhost:1234/v1, and /api/v1 is its own API, which "
                    "has no /chat/completions." % (url, _short(carried)))
            break

        low = body.lower()
        first_error = first_error or _http_message(code, url, body, base_url, api_key)
        if code == 404 and not loaded and any(h in low for h in _UNLOADED_HINTS):
            # The list to pick from holds every model on disk, so the pick may
            # well be one that is not in memory - and a server with just-in-time
            # loading off answers 404 rather than loading it.
            print("[coco] '%s' is not in memory; loading it and asking again" % model)
            load_model(base_url, api_key, model, max(timeout, 300), *load_size)
            loaded, first_error = True, ""
            continue
        if code not in (400, 422, 500):
            raise LLMError(first_error)

        print("[coco] %s refused the request (HTTP %s): %s"
              % (url, code, _short(body, 300)))
        if want and how.family not in MISTRALS and not is_mistral and (
                "mistral tokenizer" in low or "mistral model" in low):
            # An alias such as "my-server-main", behind a server that does not
            # say what it loaded - but this refusal does.
            print("[coco] '%s' is a Mistral: asking it the Mistral way" % model)
            is_mistral = learned = chunks = True
            how = make_plan()
            efforts = list(how.efforts)
            continue
        if "reasoning_effort" in payload and _named("reasoning_effort", low):
            efforts.pop(0)
            learned = True
            continue
        named = [f for f in EXTENSION_FIELDS if f in payload and _named(f, low)]
        if named:
            for field in named:
                drop[field] = _short(body, 200)
            learned = True
            continue
        if how.voice and chunks:
            chunks = False           # no "thinking" part here: plain text
            continue
        rest = [f for f in EXTENSION_FIELDS if f in payload]
        if not rest:
            raise LLMError(first_error)
        # It does not say what it dislikes: everything out of the ordinary goes,
        # for this request only.
        for field in rest:
            blunt[field] = _short(body, 200)
        efforts = []

    if learned:
        _LEARNED[(base_url, model)] = {
            "at": time.time(), "mistral": is_mistral, "drop": drop,
            "effort": dict(known["effort"], **(
                {want: efforts[0] if efforts else None}
                if how.efforts and not blunt else {}))}
    notes = list(how.notes)
    if efforts and efforts[0] != how.wished:
        notes.append(
            "this model cannot stop thinking: asked for its lowest level, '%s'"
            % efforts[0] if how.wished == "none" else
            "this model has no thinking level '%s': asked for '%s'"
            % (how.wished, efforts[0]))
    gone = set(drop) | set(blunt)
    lost = gone - _THINKING_FIELDS
    if lost & _PENALTIES and _PENALTIES & set(payload):
        lost -= _PENALTIES           # the other spelling went through
    if lost:
        notes.append("the server refuses %s: the prompt was written without"
                     % ", ".join(sorted(lost)))
    if (gone & _THINKING_FIELDS or (how.wished and not efforts)) and not (
            _THINKING_FIELDS & set(payload) or how.suffix or how.voice):
        notes.append("the server refuses the thinking setting: the model thinks, "
                     "or not, as it does by default")
    if want:
        print("[coco] thinking '%s' for %s (%s): %s" % (
            mode, what.label, how.family or "unknown family",
            json.dumps({k: v for k, v in payload.items() if k in _THINKING_FIELDS})
            + (" + '%s'" % how.suffix.strip() if how.suffix else "")
            + (" + instructions" if how.voice else "")))
    for note in notes:
        print("[coco] note:", note)
    return result, notes
