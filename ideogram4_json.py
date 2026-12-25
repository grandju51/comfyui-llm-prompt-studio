# -*- coding: utf-8 -*-
"""
Tidy the JSON caption an LLM wrote for Ideogram 4 before it goes down the graph.

Ideogram 4 was trained on one JSON layout with a fixed key order, and the
official pipeline checks every caption against it (caption_verifier.py in
github.com/ideogram-oss/ideogram4). A local LLM rarely hands that back exactly:
it wraps the JSON in a ```json fence, pretty-prints it, escapes accents as
\\uXXXX, leaves a trailing comma, writes "#fff" or a box upside down, or keeps
the aspect_ratio key the magic prompt asks for (Ideogram's own code drops it).
This puts it back in the trained form, without touching a word of what the
LLM wrote:

- the JSON object is taken out of whatever surrounds it;
- known keys only, in the trained order (top level, style_description - photo
  or non-photo order - compositional_deconstruction, each obj/text element);
- colours as uppercase #RRGGBB, at most 16 for the image and 5 per element;
- boxes as four integers [y_min, x_min, y_max, x_max] in 0-1000, each pair in
  order; a box that cannot be read is dropped, and so are all of them when the
  card asks for none;
- minified with literal non-ASCII characters, as docs/prompting.md says:
  json.dumps(caption, separators=(",", ":"), ensure_ascii=False).

An answer that holds no readable JSON is not guessed at: tidy_caption raises
ValueError and the node passes the text on as written.
"""

import json
import re

_STYLE_PHOTO = ("aesthetics", "lighting", "photo", "medium", "color_palette")
_STYLE_ART = ("aesthetics", "lighting", "medium", "art_style", "color_palette")
_ELEMENT_ORDER = {
    "obj": ("type", "bbox", "desc", "color_palette"),
    "text": ("type", "bbox", "text", "desc", "color_palette"),
}
_CAPTION_KEYS = ("compositional_deconstruction", "high_level_description",
                 "style_description")
_PALETTE_MAX_IMAGE = 16
_PALETTE_MAX_ELEMENT = 5

_HEX = re.compile(r"#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})")
_FENCE = re.compile(r"^\s*```[A-Za-z]*\s*|\s*```\s*$")
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")


def _objects(text: str):
    """Every complete JSON object of ``text``, whatever is written around them."""
    # strict=False lets a raw line break inside a string through: the LLM meant
    # \n, and dumping the result writes it as \n.
    decoder = json.JSONDecoder(strict=False)
    at = text.find("{")
    while at != -1:
        try:
            found, end = decoder.raw_decode(text, at)
        except json.JSONDecodeError:
            at = text.find("{", at + 1)
            continue
        yield found
        at = text.find("{", end)


def _parse(text: str):
    """The caption in ``text``: the JSON object that has a caption's keys.

    A sentence around it may hold braces of its own ("here is {the} JSON"), and a
    caption with a mistake in it still holds sound smaller objects: neither must
    be taken for the caption.
    """
    t = _FENCE.sub("", text or "")
    if "{" not in t:
        raise ValueError("no JSON object in the answer")
    # The one slip worth mending: a comma before a closing bracket. It could in
    # theory sit inside a string, but ", ]" in a caption is far rarer than a
    # small model's trailing comma.
    for version in (t, _TRAILING_COMMA.sub(r"\1", t)):
        for found in _objects(version):
            if any(k in found for k in _CAPTION_KEYS):
                return found
    raise ValueError("no complete caption in the answer")


def _palette(value, cap: int):
    out = []
    for c in value if isinstance(value, list) else []:
        m = _HEX.fullmatch(str(c).strip())
        if not m:
            continue
        h = m.group(1).upper()
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        h = "#" + h
        if h not in out:
            out.append(h)
    return out[:cap]


def _bbox(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        y1, x1, y2, x2 = (min(1000, max(0, int(round(float(v))))) for v in value)
    except (TypeError, ValueError):
        return None
    y1, y2 = sorted((y1, y2))
    x1, x2 = sorted((x1, x2))
    if y1 == y2 or x1 == x2:
        return None
    return [y1, x1, y2, x2]


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _style(sd, notes):
    if not isinstance(sd, dict):
        return None
    has_photo, has_art = _text(sd.get("photo")), _text(sd.get("art_style"))
    if has_photo and has_art:
        # The schema takes exactly one; the medium says which was meant.
        photo = _text(sd.get("medium")).lower() == "photograph"
        notes.append("style_description had both photo and art_style; kept %s"
                     % ("photo" if photo else "art_style"))
    elif has_photo or has_art:
        photo = bool(has_photo)
    else:
        notes.append("style_description had neither photo nor art_style; "
                     "dropped it")
        return None
    out = {}
    for key in (_STYLE_PHOTO if photo else _STYLE_ART):
        if key == "color_palette":
            pal = _palette(sd.get(key), _PALETTE_MAX_IMAGE)
            if pal:
                out[key] = pal
        else:
            v = _text(sd.get(key))
            if v:
                out[key] = v
    return out


def _element(el, keep_bboxes: bool):
    if not isinstance(el, dict):
        return None
    if isinstance(el.get("text"), (int, float)) and not isinstance(el["text"], bool):
        el = dict(el, text=str(el["text"]))   # a year or a price left unquoted
    kind = _text(el.get("type")).lower()
    if kind not in _ELEMENT_ORDER:
        kind = "text" if _text(el.get("text")) else "obj"
    if kind == "text" and not _text(el.get("text")):
        kind = "obj"   # a text element with no words to render is an object
    if not _text(el.get("desc")) and kind == "obj":
        return None
    out = {}
    for key in _ELEMENT_ORDER[kind]:
        if key == "type":
            out[key] = kind
        elif key == "bbox":
            box = _bbox(el.get("bbox")) if keep_bboxes else None
            if box:
                out[key] = box
        elif key == "color_palette":
            pal = _palette(el.get(key), _PALETTE_MAX_ELEMENT)
            if pal:
                out[key] = pal
        elif key == "text":
            # Verbatim: only the surrounding whitespace goes.
            out[key] = el["text"].strip()
        else:
            out[key] = _text(el.get(key))
    return out


def tidy_caption(text: str, keep_bboxes: bool = True):
    """Return ``(caption, aspect_ratio, notes)`` for the LLM's answer ``text``.

    ``caption`` is the minified JSON string to send to Ideogram 4,
    ``aspect_ratio`` the ratio the LLM planned for ("" if it gave none) and
    ``notes`` what was changed beyond formatting. Raises ValueError when the
    answer holds no JSON object.
    """
    data = _parse(text)
    notes = []
    ratio = _text(data.get("aspect_ratio"))
    unknown = [k for k in data if k not in (
        "aspect_ratio", "high_level_description", "style_description",
        "compositional_deconstruction")]
    if unknown:
        notes.append("dropped unknown top-level keys: %s" % ", ".join(unknown))

    out = {}
    hld = _text(data.get("high_level_description"))
    if hld:
        out["high_level_description"] = hld
    style = _style(data.get("style_description"), notes)
    if style:
        out["style_description"] = style

    cd = data.get("compositional_deconstruction")
    if not isinstance(cd, dict):
        cd = {}
        notes.append("compositional_deconstruction was missing")
    raw_elements = cd.get("elements") if isinstance(cd.get("elements"), list) else []
    elements = [e for e in (_element(el, keep_bboxes) for el in raw_elements) if e]
    if len(elements) < len(raw_elements):
        notes.append("dropped %d unreadable element(s)"
                     % (len(raw_elements) - len(elements)))
    out["compositional_deconstruction"] = {
        "background": _text(cd.get("background")),
        "elements": elements,
    }
    return json.dumps(out, ensure_ascii=False, separators=(",", ":")), ratio, notes
