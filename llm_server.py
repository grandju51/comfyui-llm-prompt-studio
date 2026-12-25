# -*- coding: utf-8 -*-
"""
Talking to the LLM server: requests, what it serves, what the model is, and
LM Studio's own load / unload.

Two rules hold for every request made here:
  - the API key is looked up for the address really contacted (store.real_key),
    so no caller can send a server the key of another one;
  - a request that can last (writing a prompt, loading a model) runs in a
    thread of its own while this one watches ComfyUI's Cancel button. Cancel
    closes the connection, which is also what tells the server to stop writing.
"""

import http.client
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

from . import store


# ------------------------------------------------------------------- requests
def endpoint(base_url: str, path: str) -> str:
    return base_url.strip().rstrip("/") + path


# LM Studio serves two APIs side by side: /v1 is the OpenAI-compatible surface
# this node talks to, /api/v1 its own one - and only the native one can free the
# memory. Both hang off the same root, so the unload address is the base_url
# with its API suffix cut off. Longest suffix first: "/openai/v1" also ends
# with "/v1" and cutting the short one would leave a dead ".../openai" root.
_API_SUFFIXES = ("/openai/v1", "/api/v1", "/api/v0", "/v1")


def server_root(base_url: str) -> str:
    root = (base_url or "").strip().rstrip("/")
    low = root.lower()
    for suffix in _API_SUFFIXES:
        if low.endswith(suffix):
            return root[: -len(suffix)]
    return root


def _request(url: str, api_key, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 method="GET" if data is None else "POST")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    key = store.real_key(url, api_key)
    if key:
        # "Unredirected": a server that redirects elsewhere does not get to
        # forward the key to that other place.
        req.add_unredirected_header("Authorization", "Bearer " + key)
    return req


def get_json(url: str, api_key, timeout: float):
    with urllib.request.urlopen(_request(url, api_key), timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def error_body(e) -> str:
    """What the server wrote next to its HTTP error, "" when nothing."""
    try:
        return e.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


class _Line:
    """The connection of one request, so that another thread can hang up."""

    def __init__(self):
        self.sock = None

    def opener(self):
        line = self

        class Http(http.client.HTTPConnection):
            def connect(self):
                super().connect()
                line.sock = self.sock

        class Https(http.client.HTTPSConnection):
            def connect(self):
                super().connect()
                line.sock = self.sock

        class HttpHandler(urllib.request.HTTPHandler):
            def http_open(self, req):
                return self.do_open(Http, req)

        class HttpsHandler(urllib.request.HTTPSHandler):
            def https_open(self, req):
                return self.do_open(Https, req)

        # build_opener adds the usual handlers: proxies, redirects, errors.
        return urllib.request.build_opener(HttpHandler, HttpsHandler)

    def hang_up(self):
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def _comfy():
    """comfy.model_management when running inside ComfyUI, else None. Never
    imported from here: it would start torch in a plain test."""
    return sys.modules.get("comfy.model_management")


def check_cancelled():
    """Stop here when the user pressed Cancel."""
    mm = _comfy()
    if mm is not None:
        mm.throw_exception_if_processing_interrupted()


def post_json(url: str, payload: dict, api_key, timeout: float):
    """POST and read the JSON answer; ComfyUI's Cancel ends it at once."""
    line = _Line()
    req = _request(url, api_key, payload)

    def call():
        with line.opener().open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    mm = _comfy()
    if mm is None:
        return call()

    box = {}

    def work():
        try:
            box["value"] = call()
        except BaseException as e:
            box["error"] = e

    check_cancelled()
    thread = threading.Thread(target=work, name="coco-llm", daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(0.15)
        if thread.is_alive() and mm.processing_interrupted():
            line.hang_up()
            print("[coco] cancelled: the connection to the LLM server is closed")
            mm.throw_exception_if_processing_interrupted()
    if "error" in box:
        raise box["error"]
    return box["value"]


def reachable(base_url: str, api_key, timeout: float = 5):
    """(True, "") when something answers at base_url, else (False, why).

    Any HTTP answer counts, a 401 or a 404 included: the server is there, and
    what is wrong with the request is for the normal error path to report.
    Only a connection that cannot be made - refused, no route, timed out - is
    the server being off. A refused key is still named, for the status dot.
    """
    try:
        with urllib.request.urlopen(_request(endpoint(base_url, "/models"), api_key),
                                    timeout=timeout):
            return True, ""
    except urllib.error.HTTPError as e:
        return True, "key refused" if e.code in (401, 403) else ""
    except Exception as e:
        return False, str(getattr(e, "reason", e) or e)


# --------------------------------------------------------- which models are there
# Everything the front-end can leave in the `model` field that means "pick the
# chat model loaded at the address yourself". The dropdown's own two non-model
# entries are in here, so what it shows is exactly what it sends: no label to
# translate back into a name on the way out, and nothing to get wrong when a
# workflow saved by an older version arrives with one of the old placeholders.
AUTO_MODEL = {
    "", "auto", "(auto)", "(loading...)", "(no models found)",
    "(server unreachable)", "-- click 🔄 refresh models --",
    "-- click 🔄 detect model --",
    "(auto) use the loaded model", "✏️ type a name…",
}
# Substrings that mark a NON-chat model (text encoders, embeddings, etc.).
_NON_CHAT_HINTS = (
    "embed", "embedding", "bge", "gte", "e5-", "rerank", "clip",
    "text-encoder", "text_encoder", "t5", "whisper", "tts", "vae",
)


def looks_chat(model) -> bool:
    """False for what a chat request can never use: encoders, embeddings, TTS."""
    low = str(model).lower()
    return not any(h in low for h in _NON_CHAT_HINTS)


def served_entries(base_url: str, api_key, timeout: float = 10):
    """The entries of /v1/models (server order), as dicts."""
    data = get_json(endpoint(base_url, "/models"), api_key, timeout)
    items = data.get("data", data) if isinstance(data, dict) else data
    out = []
    for it in items or []:
        if isinstance(it, str):
            it = {"id": it}
        if isinstance(it, dict) and (it.get("id") or it.get("name")):
            out.append(dict(it, id=it.get("id") or it.get("name")))
    return out


def list_models(base_url: str, api_key, timeout: float = 10):
    """The model ids served at base_url (server order preserved)."""
    return [it["id"] for it in served_entries(base_url, api_key, timeout)]


def native_entries(base_url: str, api_key, timeout: float = 10):
    """LM Studio's own model list: every model on disk, in memory or not.

    /v1/models is the OpenAI surface, and what it advertises is up to the
    server: with just-in-time loading off, LM Studio lists there only what is
    already in memory. Its native /api/v1/models (0.4.0 and up) always answers
    the whole catalogue, and says of each model what it is and whether it is
    loaded. Another server has no such address: this raises, or returns [].
    """
    data = get_json(server_root(base_url) + "/api/v1/models", api_key, timeout)
    models = data.get("models") if isinstance(data, dict) else None
    return [m for m in models or [] if isinstance(m, dict) and
            str(m.get("key") or "").strip()]


def merge_models(served, catalogue):
    """The served ones first - they cost no load time - then the rest on disk."""
    out, seen = [], set()
    for m in list(served or []) + list(catalogue or []):
        low = str(m).strip().lower()
        if low and low not in seen:
            seen.add(low)
            out.append(m)
    return out


def chat_models_first(models):
    """Same list, chat models on top - for the front-end dropdown.

    The hints are substrings, so a legitimate name could match one by accident
    ('t5' inside a model's own name). Dropping the matches would hide it for
    good; sorting them to the bottom keeps every model reachable and still puts
    the useful ones under the cursor.
    """
    return ([m for m in models if looks_chat(m)]
            + [m for m in models if not looks_chat(m)])


def pick_auto(base_url: str, native, served):
    """(model, why) for "(auto)"; ("", "") when nothing is listed.

    LM Studio's /v1/models lists everything on disk in its own order, so its
    first entry is just any model - loading it can take minutes and may push
    out the one in use. Its native list says what is in memory: that comes
    first, then the model last used at this address, and only then the first of
    the list. Elsewhere (vLLM) what is listed is what is loaded.
    """
    def name(m):
        return str(m["key"]).strip()

    last = str((store.LAST_MODELS.get(store.origin(base_url)) or {})
               .get("model") or "")
    if native:
        llms = [m for m in native if str(m.get("type") or "llm") == "llm"]
        loaded = [name(m) for m in llms if m.get("loaded_instances")]
        if loaded:
            return (last if last in loaded else loaded[0]), "loaded in LM Studio"
        names = [name(m) for m in llms]
        if last in names:
            return last, "none is loaded; the last one used at this address"
        chat = [m for m in names if looks_chat(m)] or names
        if chat:
            return chat[0], "none is loaded; the first of the list"
    chat = [m for m in served or [] if looks_chat(m)]
    if chat:
        return chat[0], "served at this address"
    return (served[0], "the only one listed") if served else ("", "")


def suggest_model(base_url: str, api_key, timeout: float = 10):
    """(model, why): what "(auto)" stands for right now. Raises when the
    server lists nothing at all because it cannot be asked."""
    native = []
    try:
        native = native_entries(base_url, api_key, timeout)
    except Exception:
        pass        # not LM Studio, or an older one
    served = [] if native else list_models(base_url, api_key, timeout)
    return pick_auto(base_url, native, served)


def resolve_model(base_url: str, api_key, model: str, timeout: float) -> str:
    """The typed model, or the one "(auto)" stands for."""
    m = (model or "").strip()
    if m and m.lower() not in AUTO_MODEL:
        return m
    try:
        picked, why = suggest_model(base_url, api_key, min(timeout, 15))
        if picked:
            print("[coco] (auto) -> %s (%s)" % (picked, why))
            return picked
    except Exception as e:
        print("[coco] auto model detection failed:", e)
    return "local-model"


def remember_model(base_url: str, model: str):
    """The model that just answered at this address: "(auto)" may need it."""
    where = store.origin(base_url)
    if where and (store.LAST_MODELS.get(where) or {}).get("model") != model:
        store.LAST_MODELS.put(where, {"model": model})


# ------------------------------------------------------------ what is a model?
class Model:
    """What the thinking switches need to know about a model.

    names    what to read the family from, best first. The model's own name
             usually says it all; but vLLM serves a model under whatever
             --served-model-name says, and "my-server-main" tells nothing. The
             path it really loaded comes next: its last part, then all of it.
    kind     the server: "lmstudio", "vllm", "llamacpp"... "" when unknown.
    arch     LM Studio: the architecture of the file, which a rename keeps.
    options  LM Studio: the reasoning settings it knows for this model, [] for
             none; None when the server does not tell.
    default  LM Studio: the one in force when the request says nothing.
    """

    def __init__(self, name, path="", kind="", arch="", options=None, default=""):
        path = path.rstrip("/")
        self.names = [n for n in (name, path.rsplit("/", 1)[-1], path) if n]
        self.kind, self.arch = kind, arch
        self.options, self.default = options, default

    @property
    def label(self) -> str:
        """For the log: "my-server-main (mistralai/Mistral-Small-4-119B-2603)"."""
        name, path = self.names[0], self.names[-1]
        return name if path == name else "%s (%s)" % (name, path)


# { (base_url, model): (time, Model) }
_MODELS = {}
_MODELS_TTL = 300


def describe(base_url: str, api_key, model: str, timeout: float) -> Model:
    """Ask the server what ``model`` really is. Never raises: a server that
    says nothing leaves the name as the only clue."""
    key = (base_url, model)
    hit = _MODELS.get(key)
    if hit and time.time() - hit[0] < _MODELS_TTL:
        return hit[1]
    wait = min(timeout, 15)
    found = None
    try:
        entries = native_entries(base_url, api_key, wait)
    except Exception:
        entries = []
    if entries:
        found = _from_lmstudio(entries, model)
    else:
        try:
            for it in served_entries(base_url, api_key, wait):
                if it["id"] == model:
                    root = str(it.get("root") or "").strip()
                    found = Model(model, path="" if root == model else root,
                                  kind=str(it.get("owned_by") or "").strip().lower())
                    break
        except Exception as e:
            print("[coco] could not ask what '%s' really is: %s" % (model, e))
            return Model(model)
    found = found or Model(model)
    _MODELS[key] = (time.time(), found)
    return found


def _from_lmstudio(entries, model: str) -> Model:
    # An older 0.4 does not tell the reasoning settings: silence then means
    # "unknown", and not "this model has none".
    told = any("reasoning" in (m.get("capabilities") or {}) for m in entries)
    wanted = model.strip().lower()
    for m in entries:
        names = {str(m["key"]).strip().lower()} | {
            str(i.get("id") if isinstance(i, dict) else i).strip().lower()
            for i in m.get("loaded_instances") or []}
        if wanted not in names:
            continue
        info = (m.get("capabilities") or {}).get("reasoning")
        options = [str(o) for o in (info or {}).get("allowed_options") or []]
        return Model(model, path=str(m["key"]) if len(names) > 1 else "",
                     kind="lmstudio", arch=str(m.get("architecture") or "").lower(),
                     options=options if told else None,
                     default=str((info or {}).get("default") or ""))
    return Model(model, kind="lmstudio")


# ------------------------------------------------- LM Studio: load and unload
def loaded_instances(root: str, api_key, model: str, timeout: float):
    """(instance id, config) pairs LM Studio currently holds for ``model``.

    An instance id is usually the model key itself, but the same model loaded
    twice gets one entry per copy - and unloading takes ids, not names, so the
    list is what has to be walked to really empty the VRAM. The config comes
    along because a copy already in memory was loaded with a context size that
    may not be the one asked for, and only a reload can change it.
    """
    wanted = (model or "").strip().lower()
    found = []
    for m in native_entries(root, api_key, timeout):
        key = str(m["key"]).strip().lower()
        for inst in m.get("loaded_instances") or []:
            if isinstance(inst, dict):
                iid, cfg = inst.get("id"), inst.get("config") or {}
            else:
                iid, cfg = inst, {}
            if iid and (key == wanted or str(iid).strip().lower() == wanted):
                found.append((iid, cfg))
    return found


def _wrong_size(cfg: dict, context_length: int, parallel: int) -> str:
    """Why a copy already in memory does not match the asked-for size, if so.

    LM Studio reserves ``context_length`` tokens PER slot, so what a model
    really books is context_length x parallel - 60416 x 4 = 241664 tokens next
    to a 17 GB model is what makes a 24 GB card run out mid-prompt. Neither can
    be changed on a live instance, so a mismatch has to be reported here for
    the caller to reload.
    """
    if context_length > 0 and int(cfg.get("context_length") or 0) != context_length:
        return "context_length %s -> %d" % (cfg.get("context_length"), context_length)
    if parallel > 0 and int(cfg.get("parallel") or 0) != parallel:
        return "parallel %s -> %d" % (cfg.get("parallel"), parallel)
    return ""


def load_model(base_url: str, api_key, model: str, timeout: float = 300,
               context_length: int = 0, parallel: int = 0):
    """Put ``model`` in memory before the request, at the asked-for size.

    LM Studio loads a model on its own when a request names one (JIT), so this
    is only the explicit half of the load -> prompt -> unload cycle: it makes
    the run work with JIT turned off, and it gives the loading time its own line
    in the log instead of hiding it inside the chat timeout. Asking twice is NOT
    free - a second load builds a SECOND instance ('model:2') and costs the VRAM
    twice - hence the lookup first. A copy already there but loaded at another
    size is dropped and loaded again, because that size is fixed at load time
    and is the whole point of asking. Failure is never fatal: the chat request
    that follows falls back to whatever the server does by itself.
    """
    root = server_root(base_url)
    try:
        live = loaded_instances(root, api_key, model, min(timeout, 15))
    except Exception as e:
        print("[coco] load: could not list the loaded models (%s)" % e)
        return
    if live:
        mismatch = _wrong_size(live[0][1], context_length, parallel)
        if not mismatch:
            return
        print("[coco] '%s' is loaded with %s; reloading it" % (live[0][0], mismatch))
        unload_model(base_url, api_key, model, min(timeout, 60))
    body = {"model": model}
    if context_length > 0:
        body["context_length"] = context_length
    if parallel > 0:
        body["parallel"] = parallel
    try:
        res = post_json(root + "/api/v1/models/load", body, api_key, timeout)
        print("[coco] loaded '%s' in %ss%s"
              % (res.get("instance_id", model), res.get("load_time_seconds", "?"),
                 (" (context %d x %d slot(s))" % (context_length, parallel or 1))
                 if context_length > 0 else ""))
    except urllib.error.HTTPError as e:
        print("[coco] load failed (HTTP %s); leaving it to the server\n%s"
              % (e.code, error_body(e)))
    except Exception as e:
        print("[coco] load failed (%s); leaving it to the server" % e)


def unload_model(base_url: str, api_key, model: str, timeout: float = 60):
    """Ask LM Studio to drop ``model`` from memory once the answer is in.

    This is a side effect, never a result: whatever happens here the prompt is
    already written, so a server that cannot unload only prints a line. An
    LM Studio before 0.4.0 has no /api/v1 at all and answers 404 on the address
    - the message says so instead of pretending the memory was freed.
    """
    root = server_root(base_url)
    url = root + "/api/v1/models/unload"
    try:
        targets = loaded_instances(root, api_key, model, min(timeout, 15))
    except Exception as e:
        # No listing (old build, another backend): name the model directly and
        # let the server be the judge of whether it is loaded.
        print("[coco] unload: could not list the loaded models (%s)" % e)
        targets = []
    for iid in [iid for iid, _cfg in targets] or [model]:
        try:
            post_json(url, {"instance_id": iid}, api_key, timeout)
            print("[coco] unloaded '%s' from %s" % (iid, root))
        except urllib.error.HTTPError as e:
            body = error_body(e)
            if "model_not_found" in body:
                print("[coco] unload: '%s' was not loaded any more" % iid)
            elif e.code == 404:
                print("[coco] unload: %s has no /api/v1/models/unload (LM Studio "
                      "0.4.0 and up only); model left in memory" % root)
            else:
                print("[coco] unload failed (HTTP %s) on %s\n%s" % (e.code, url, body))
        except Exception as e:
            print("[coco] unload failed on %s: %s" % (url, e))
