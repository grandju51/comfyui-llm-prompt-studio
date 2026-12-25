# -*- coding: utf-8 -*-
"""Loads the node pack for the tests, without ComfyUI.

    python -m unittest discover -s tests

The folder's name has dashes, so it cannot be imported by name; and its
__init__.py wants ComfyUI's server. So the modules are loaded one by one, under
a package called "coco". What the node remembers goes to a temporary folder.
"""

import atexit
import pathlib
import shutil
import sys
import tempfile
import types

ROOT = pathlib.Path(__file__).resolve().parent.parent

if "coco" not in sys.modules:
    sys.dont_write_bytecode = True
    _package = types.ModuleType("coco")
    _package.__path__ = [str(ROOT)]
    sys.modules["coco"] = _package

from coco import (  # noqa: E402
    chat, civitai_prompt, ideogram4_json, llm_server, nodes, prompt_templates,
    store, tags, thinking,
)

_DATA = tempfile.mkdtemp(prefix="coco-tests-")
atexit.register(shutil.rmtree, _DATA, ignore_errors=True)
store.data_dir = lambda: _DATA


def forget():
    """Back to the state of a ComfyUI that just started, with empty files."""
    for table in (chat._LEARNED, llm_server._MODELS, nodes._HISTORY,
                  nodes._STORY_MEMO, nodes._DEGRADED, nodes._COVERED,
                  store._SESSION_KEYS, store._LIVE, store._RESULTS):
        table.clear()
    for f in (store.LAST_PROMPTS, store.SEQUENCES, store.LAST_MODELS, store._KEYS):
        f._data = {}


def restart():
    """The same, but what is on disk stays."""
    kept = {f: dict(f.read()) for f in (store.LAST_PROMPTS, store.SEQUENCES,
                                        store.LAST_MODELS, store._KEYS)}
    forget()
    for f, data in kept.items():
        f._data = data
