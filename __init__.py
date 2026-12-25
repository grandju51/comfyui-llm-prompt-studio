# -*- coding: utf-8 -*-
"""
ComfyUI - LLM Prompt Studio
Connect to LM Studio or vLLM (OpenAI-compatible) and generate optimized
image / video / music prompts from inside ComfyUI.
"""

import asyncio

from . import civitai_prompt, llm_server, nodes, store, tags, text_preview
from .prompt_templates import LEGACY_NAMES, TEMPLATES

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
for _module in (nodes, civitai_prompt, text_preview, tags):
    NODE_CLASS_MAPPINGS.update(_module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_module.NODE_DISPLAY_NAME_MAPPINGS)

# Tell ComfyUI where the front-end JS lives.
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]


# --------------------------------------------------------------------------
# Server routes used by the front-end JS:
#   POST /llm_prompt_studio/key  {base_url, key}  -> { "placeholder": ... }
#   GET  /llm_prompt_studio/models?base_url=...&api_key=...
#   GET  /llm_prompt_studio/status?base_url=...&api_key=...
#   GET  /llm_prompt_studio/templates             -> { name: template }
#   GET  /llm_prompt_studio/legacy_names          -> { old name: today's name }
# A real key only ever travels in the POST; the others are sent its placeholder.
# --------------------------------------------------------------------------
try:
    import server  # ComfyUI's PromptServer module
    from aiohttp import web

    _comfy = server.PromptServer.instance
    routes = _comfy.routes

    # Before anything is queued: the API key goes out of what images will hold,
    # and the final prompt gets a place in it.
    _comfy.add_on_prompt_handler(store.on_prompt)

    def _in_thread(fn, *args):
        return asyncio.get_running_loop().run_in_executor(None, fn, *args)

    def _address(request):
        return (request.query.get("base_url", "http://localhost:1234/v1"),
                request.query.get("api_key", ""))

    @routes.post("/llm_prompt_studio/key")
    async def _route_key(request):
        data = await request.json()
        key, base_url = data.get("key"), data.get("base_url")
        if not store.is_secret(key):
            return web.json_response({"placeholder": key})
        return web.json_response(
            {"placeholder": await _in_thread(store.save_key, base_url, key)})

    @routes.get("/llm_prompt_studio/models")
    async def _route_models(request):
        base_url, api_key = _address(request)

        async def _call(fn):
            """Either half may be missing: vLLM has no native API, and a dead
            address has neither. One answer is enough to fill the list."""
            try:
                return await _in_thread(fn, base_url, api_key), None
            except Exception as e:
                return [], str(e)

        # What the address serves right now, plus everything else it holds on
        # disk - picking a model you have but have not loaded is the point.
        (served, served_err), (native, native_err) = await asyncio.gather(
            _call(llm_server.list_models), _call(llm_server.native_entries))
        models = llm_server.merge_models(served, [m["key"] for m in native])
        if not models:
            return web.json_response({
                "models": [], "suggested": None,
                "error": served_err or native_err or "no model listed"})
        # Chat models on top: the dropdown is read top-down and an encoder is
        # never an answer to "which model writes my prompt". The suggestion is
        # what "(auto)" stands for.
        return web.json_response({
            "models": llm_server.chat_models_first(models),
            "suggested": llm_server.pick_auto(base_url, native, served)[0] or None,
        })

    @routes.get("/llm_prompt_studio/templates")
    async def _route_templates(request):
        # Renamed cards are served under their old name too, so a workflow saved
        # before the rename still finds its preset. The dropdown is built from
        # TEMPLATE_ORDER, so these aliases never show up as extra entries.
        payload = dict(TEMPLATES)
        payload.update({old: TEMPLATES[new] for old, new in LEGACY_NAMES.items()
                        if new in TEMPLATES})
        return web.json_response(payload)

    @routes.get("/llm_prompt_studio/legacy_names")
    async def _route_legacy(request):
        return web.json_response(LEGACY_NAMES)

    @routes.get("/llm_prompt_studio/status")
    async def _route_status(request):
        # Feeds the dot on the node's title. Short timeout: it is polled.
        base_url, api_key = _address(request)
        up, why = await _in_thread(llm_server.reachable, base_url, api_key, 3)
        return web.json_response({"online": up, "error": why})

    print("[LLM Prompt Studio] routes registered.")

except Exception as e:  # pragma: no cover - keeps node usable without the server
    print("[LLM Prompt Studio] could not register web routes:", e)
