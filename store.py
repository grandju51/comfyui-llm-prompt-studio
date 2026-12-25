# -*- coding: utf-8 -*-
"""
What coco remembers, and where: API keys, last prompts, sequence sheets, and
the final prompt written into the images.

Files go to ComfyUI's system user directory (user/__llm_prompt_studio), which
ComfyUI never serves over HTTP - unlike user/default, readable through
/userdata, and unlike a custom node's web/ folder.

API keys
--------
A key typed on the node used to travel with everything ComfyUI saves: the
workflow file, and the `prompt` and `workflow` text of every PNG. Now the key
stays here and the workflow only carries a placeholder, "(saved key #3f9a2c1b)".
Two rules make that safe:
  - the number is random. It is not derived from the key, so an image tells
    nothing about it, not even enough to check a guess;
  - a key belongs to the server it was typed for (scheme, host, port). A
    workflow that carries the placeholder but points at another address gets
    no key at all.
"""

import collections
import hashlib
import json
import os
import re
import secrets
import sys
import threading
import time
import urllib.parse

NODE_CLASS = "LLMPromptStudio"
# Our nodes that have an api_key input.
KEY_CLASSES = {NODE_CLASS, "LLMTextTokenPreview"}

_LOCK = threading.RLock()


# ---------------------------------------------------------------------- files
def data_dir() -> str:
    """The folder the files below live in, created on first use."""
    try:
        import folder_paths
        path = folder_paths.get_system_user_directory("llm_prompt_studio")
    except Exception:
        # A ComfyUI without system user directories, or no ComfyUI (tests).
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(path, mode=0o700, exist_ok=True)
    return path


class JsonFile:
    """A dict kept in a JSON file: read once, written whole and atomically.

    ``cap`` bounds it: past that many entries the oldest go (by their "time").
    ``private`` makes the file readable by its owner only.
    """

    def __init__(self, name: str, cap: int = 0, private: bool = False):
        self.name, self.cap, self.private = name, cap, private
        self._data = None

    @property
    def path(self) -> str:
        return os.path.join(data_dir(), self.name)

    def read(self) -> dict:
        with _LOCK:
            if self._data is None:
                self._data = {}
                try:
                    with open(self.path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, dict):
                        self._data = data
                except FileNotFoundError:
                    pass
                except Exception as e:
                    # Starting over would overwrite it: keep a copy first.
                    print("[coco] %s is unreadable (%s); kept as %s.unreadable"
                          % (self.path, e, self.name))
                    try:
                        os.replace(self.path, self.path + ".unreadable")
                    except OSError:
                        pass
            return self._data

    def get(self, key, default=None):
        with _LOCK:
            return self.read().get(key, default)

    def put(self, key, value: dict):
        with _LOCK:
            data = self.read()
            data[key] = dict(value, time=time.strftime("%Y-%m-%d %H:%M:%S"))
            if self.cap and len(data) > self.cap:
                oldest = sorted(data, key=lambda k: str(
                    (data[k] or {}).get("time", "") if isinstance(data[k], dict)
                    else ""))
                for k in oldest[: len(data) - self.cap]:
                    if k != key:
                        del data[k]
            self._write()

    def _write(self):
        tmp = self.path + ".tmp"
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                         0o600 if self.private else 0o644)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)
        except Exception as e:
            print("[coco] could not save %s: %s" % (self.name, e))


# Kept on disk: the LLM being off is exactly what a ComfyUI restart looks like,
# and a memory that dies with the process would be empty right when needed.
LAST_PROMPTS = JsonFile("last_prompts.json", cap=500)
SEQUENCES = JsonFile("sequences.json", cap=200)
# { "auto": last model used at each address } - what "(auto)" falls back on.
LAST_MODELS = JsonFile("last_models.json", cap=100)
_KEYS = JsonFile("api_keys.json", private=True)


# ------------------------------------------------------------------- API keys
# What people type when the server wants no key. None of these is a secret, so
# they stay where they are and old workflows do not change.
_NO_KEY = {
    "", "lm-studio", "lmstudio", "lm studio", "none", "null", "empty", "no-key",
    "nokey", "no key", "not-needed", "not needed", "sk-no-key-required",
    "sk-no-key", "local", "dummy", "ollama", "vllm", "test", "x", "-",
}
_PLACEHOLDER = "(saved key #%s)"
_PLACEHOLDER_RE = re.compile(r"^\(saved key #([0-9a-f]{8})\)$")
# Keys that came with a request to /prompt rather than from the node's box:
# kept for this session only. { id: {"origin": ..., "key": ...} }
_SESSION_KEYS = {}


def is_placeholder(value) -> bool:
    return isinstance(value, str) and bool(_PLACEHOLDER_RE.match(value.strip()))


def is_secret(value) -> bool:
    """Whether an api_key value is a real key, to be kept out of the files."""
    return (isinstance(value, str) and value.strip().lower() not in _NO_KEY
            and not is_placeholder(value))


def origin(url) -> str:
    """scheme://host:port of an address, "" when there is none to read."""
    try:
        u = urllib.parse.urlsplit(str(url or "").strip())
        if not u.hostname:
            return ""
        port = u.port or {"https": 443, "http": 80}.get(u.scheme.lower(), 0)
        return "%s://%s:%s" % (u.scheme.lower(), u.hostname.lower(), port)
    except ValueError:
        return ""


def save_key(base_url, key: str, persist: bool = True) -> str:
    """Keep ``key`` for the server at ``base_url``; returns its placeholder."""
    key, where = key.strip(), origin(base_url)
    with _LOCK:
        pools = [_KEYS.read()] if persist else [_KEYS.read(), _SESSION_KEYS]
        for pool in pools:
            for kid, entry in pool.items():
                # An address wired from another node cannot always be read
                # here: the same key then keeps the same number, or the node
                # would see a new input, and run again, on every queue.
                if entry.get("key") == key and (
                        entry.get("origin") == where or not where):
                    return _PLACEHOLDER % kid
        kid = secrets.token_hex(4)
        entry = {"origin": where, "key": key}
        if persist:
            _KEYS.put(kid, entry)
        else:
            _SESSION_KEYS[kid] = entry
        return _PLACEHOLDER % kid


def real_key(url, value) -> str:
    """The key to send to ``url`` for an api_key widget holding ``value``.

    Called with the address really contacted, at the last moment, so the rule
    "a key only goes to the server it was typed for" cannot be bypassed by a
    caller. A placeholder this machine does not know (a workflow from another
    computer, a deleted file) falls back on the last key saved for that same
    server.
    """
    value = value.strip() if isinstance(value, str) else ""
    m = _PLACEHOLDER_RE.match(value)
    if not m:
        return value
    where = origin(url)
    if not where:
        return ""
    with _LOCK:
        saved = _KEYS.read()
        entry = saved.get(m.group(1)) or _SESSION_KEYS.get(m.group(1))
        if entry:
            if not entry.get("origin"):
                # Came through /prompt with an address wired from another node:
                # it is bound to the first server it is used with.
                entry["origin"] = where
            if entry["origin"] == where:
                return entry["key"]
        mine = [e for e in saved.values() if e.get("origin") == where]
        if mine:
            return max(mine, key=lambda e: str(e.get("time", "")))["key"]
    return ""


def key_is_missing(url, value) -> bool:
    """A placeholder with no key behind it here: worth its own message."""
    return is_placeholder(value) and not real_key(url, value)


def _swap(obj, table):
    """``obj`` with every string found in ``table`` replaced, in place."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            obj[k] = _swap(v, table)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            obj[i] = _swap(v, table)
    elif isinstance(obj, str) and obj.strip() in table:
        return table[obj.strip()]
    return obj


def _linked_text(graph, value) -> str:
    """The text behind an input: itself, or that of the node wired into it."""
    if isinstance(value, str):
        return value
    if _is_link(value):
        node = graph.get(str(value[0]))
        inputs = (node.get("inputs") if isinstance(node, dict) else None) or {}
        texts = [v for v in inputs.values() if isinstance(v, str)]
        if len(texts) == 1:
            return texts[0]
    return ""


def _is_link(value) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 2


def _typed_behind(graph, link):
    """The node a wired api_key comes from, as (node, name of the input holding
    the text). None when that node also feeds something else: whatever that is
    needs the text as it stands."""
    source = graph.get(str(link[0]))
    inputs = source.get("inputs") if isinstance(source, dict) else None
    texts = [k for k, v in (inputs or {}).items() if isinstance(v, str)]
    if len(texts) != 1:
        return None
    for node in graph.values():
        for name, value in ((node or {}).get("inputs") or {}).items():
            if _is_link(value) and str(value[0]) == str(link[0]) and not (
                    name == "api_key" and node.get("class_type") in KEY_CLASSES):
                return None
    return source, texts[0]


def hide_keys(json_data):
    """Take the API keys out of a prompt about to be queued.

    ComfyUI writes the graph and the workflow into every image, so this runs
    before either is queued. The node's own page already replaces a typed key;
    this catches what did not go through it: a script calling /prompt, a page
    loaded before an update, a workflow holding an old key.
    """
    graph = json_data.get("prompt")
    if not isinstance(graph, dict):
        return
    table, holders = {}, set()
    for nid, node in graph.items():
        if not isinstance(node, dict) or node.get("class_type") not in KEY_CLASSES:
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        holder, name = inputs, "api_key"
        if _is_link(inputs.get("api_key")):
            behind = _typed_behind(graph, inputs["api_key"])
            if behind is None:
                print("[coco] node %s: its api_key is wired from a node that is "
                      "not only a key. If a key is typed there, it stays in the "
                      "images: type it in the api_key box instead." % nid)
                continue
            holder, name = behind[0]["inputs"], behind[1]
            holders.add(behind[0].get("class_type"))
        if is_secret(holder.get(name)):
            key = holder[name].strip()
            table[key] = holder[name] = save_key(
                _linked_text(graph, inputs.get("base_url")), key, persist=False)

    png = (json_data.get("extra_data") or {}).get("extra_pnginfo")
    workflow = png.get("workflow") if isinstance(png, dict) else None
    if not isinstance(workflow, dict):
        return
    # A bypassed node is not in the graph but still is in the workflow: any key
    # already known is looked for there too.
    with _LOCK:
        for pool in (_KEYS.read(), _SESSION_KEYS):
            for kid, entry in pool.items():
                table.setdefault(entry.get("key"), _PLACEHOLDER % kid)
    if not table:
        return
    subgraphs = (workflow.get("definitions") or {}).get("subgraphs") or []
    # Where the value of an api_key box can be written: our nodes, a node wired
    # into it (the frontend's own Primitive node is not in the graph), and a
    # subgraph showing the box on its outside.
    ours = KEY_CLASSES | {"PrimitiveNode"} | holders | {
        sg.get("id") for sg in subgraphs if isinstance(sg, dict)}
    for level in [workflow] + [sg for sg in subgraphs if isinstance(sg, dict)]:
        for node in level.get("nodes") or []:
            if isinstance(node, dict) and node.get("type") in ours:
                _swap(node, table)


# ------------------------------------------------------- whose memory is this?
# Node ids start at 1 in every workflow, so a memory filed under the node id
# alone handed one workflow the story of another. It is filed under the
# workflow's own id as well; the frontend gives each new workflow a fresh one.
_NIL_ID = "00000000-0000-0000-0000-000000000000"


def workflow_id(png) -> str:
    wf = png.get("workflow") if isinstance(png, dict) else None
    wid = str(wf.get("id") or "") if isinstance(wf, dict) else ""
    return "" if wid == _NIL_ID else wid


def scope(unique_id, png, graph) -> str:
    """The name one node's memory is filed under.

    A prompt sent through the API carries no workflow, hence no id: what stands
    in for it is the shape of the graph (which node is what), so a script that
    sends the same workflow with another text finds its memory again.
    """
    wid = workflow_id(png)
    if not wid:
        shape = sorted((str(k), str((n or {}).get("class_type")))
                       for k, n in (graph or {}).items() if isinstance(n, dict))
        wid = "api-" + digest(shape)[:12]
    return "%s|%s" % (wid, unique_id if unique_id is not None else "_default")


def digest(value) -> str:
    return hashlib.sha1(json.dumps(value, sort_keys=True, default=str)
                        .encode("utf-8")).hexdigest()


def running():
    """(graph, extra_pnginfo) of the prompt ComfyUI is running right now.

    IS_CHANGED is handed neither - it gets an empty graph - so they are read
    from the queue. ({}, {}) when that is not possible.
    """
    try:
        queue = sys.modules["server"].PromptServer.instance.prompt_queue
        items = list(queue.currently_running.values())
        if len(items) > 1:
            from comfy_execution.utils import get_executing_context
            pid = get_executing_context().prompt_id
            items = [i for i in items if i[1] == pid]
        return items[0][2] or {}, (items[0][3] or {}).get("extra_pnginfo") or {}
    except Exception:
        return {}, {}


# ------------------------------------------------- the final prompt, in images
# ComfyUI writes the graph into an image: it holds the idea typed on the node,
# not what the LLM made of it. So a "coco" text is added next to it. SaveImage
# writes every key of extra_pnginfo, and that dict is the same object for the
# whole run: filling it while the node runs is enough.
#
# Except when the node does not run. On a fixed seed ComfyUI serves it from its
# cache, and the image would come out without its prompt. IS_CHANGED does run
# every time, but on a copy of the dict; the "run" number in it leads back to
# the live one.
PNG_KEY = "coco"
_LIVE = collections.OrderedDict()       # run -> the "coco" dict of that run
_RESULTS = collections.OrderedDict()    # signature of the inputs -> its prompts


def _bounded(table, size):
    while len(table) > size:
        table.popitem(last=False)


def open_record(json_data):
    """Give a prompt about to be queued its (still empty) "coco" text."""
    graph = json_data.get("prompt")
    if not isinstance(graph, dict) or not any(
            isinstance(n, dict) and n.get("class_type") == NODE_CLASS
            for n in graph.values()):
        return
    extra = json_data.get("extra_data")
    if not isinstance(extra, dict):
        extra = json_data["extra_data"] = {}
    if not isinstance(extra.get("extra_pnginfo"), dict):
        extra["extra_pnginfo"] = {}
    run = secrets.token_hex(6)
    record = extra["extra_pnginfo"][PNG_KEY] = {"run": run, "nodes": {}}
    with _LOCK:
        _LIVE[run] = record
        _bounded(_LIVE, 2000)


def _inputs_signature(graph, unique_id) -> str:
    """What the node's result depends on: its inputs, and every node above."""
    todo, seen = [str(unique_id)], {}
    while todo:
        nid = todo.pop()
        node = graph.get(nid) if isinstance(graph, dict) else None
        if nid in seen or not isinstance(node, dict):
            continue
        inputs = node.get("inputs") or {}
        seen[nid] = [node.get("class_type"), inputs]
        todo += [str(v[0]) for v in inputs.values() if _is_link(v)]
    return digest([str(unique_id), seen])


def record_result(png, graph, unique_id, result: dict):
    """The node ran: note what it wrote, for this image and for cached runs."""
    with _LOCK:
        _RESULTS[_inputs_signature(graph, unique_id)] = result
        _bounded(_RESULTS, 300)
        record = png.get(PNG_KEY) if isinstance(png, dict) else None
        if isinstance(record, dict) and isinstance(record.get("nodes"), dict):
            record["nodes"][str(unique_id)] = result


def recall_result(png, graph, unique_id):
    """The node may be served from the cache: note what it wrote back then. If
    it does run, record_result replaces this."""
    record = png.get(PNG_KEY) if isinstance(png, dict) else None
    if not isinstance(record, dict):
        return
    with _LOCK:
        live = _LIVE.get(record.get("run"))
        result = _RESULTS.get(_inputs_signature(graph, unique_id))
        if live is not None and result is not None:
            live["nodes"][str(unique_id)] = result


def on_prompt(json_data):
    """PromptServer handler: runs on every prompt before it is queued.

    It must hand the prompt back whatever happens: a problem here costs the
    metadata, never the run - except for a key, which is then taken out bluntly.
    """
    try:
        hide_keys(json_data)
    except Exception as e:
        print("[coco] could not move the API key out of the prompt:", e)
        for node in (json_data.get("prompt") or {}).values():
            if isinstance(node, dict) and node.get("class_type") in KEY_CLASSES \
                    and is_secret((node.get("inputs") or {}).get("api_key")):
                node["inputs"]["api_key"] = ""
    try:
        open_record(json_data)
    except Exception as e:
        print("[coco] could not prepare the image metadata:", e)
    return json_data
