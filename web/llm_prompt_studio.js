import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_NAME = "LLMPromptStudio";
const NODE_NAMES = new Set([NODE_NAME]);
// Both draw whatever the run sent back: the count alone for the simple one,
// the count plus the text it counted for the other.
const PREVIEW_NODES = new Set(["LLMTextTokenPreview", "LLMTokenCount"]);
const DEFAULT_URL = "http://localhost:1234/v1";

// ---------------------------------------------------------------- the basics
function getWidget(node, name) {
    return node.widgets?.find((w) => w.name === name);
}

function redraw() {
    app.graph?.setDirtyCanvas(true, true);
}

// A message of a run comes as a list, ComfyUI's way.
function asText(v) {
    return Array.isArray(v) ? v.join("") : String(v ?? "");
}

async function getJson(path) {
    const r = await api.fetchApi(path);
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
}

// The root of the workflow on screen, even while a subgraph is open.
function rootGraph() {
    return app.rootGraph ?? app.graph;
}

// Every node of the workflow, those inside subgraphs included.
function allNodes(root = rootGraph()) {
    const levels = [root, ...(root?.subgraphs?.values?.() || [])];
    return levels.flatMap((g) => g?.nodes ?? g?._nodes ?? []);
}

// The node behind an execution id: "7", or "12:5" for node 5 of the subgraph
// that node 12 stands for.
function nodeAt(path) {
    let graph = rootGraph();
    let node = null;
    for (const id of String(path).split(":")) {
        if (node) graph = node.subgraph;
        node = graph?.getNodeById?.(id) ?? graph?.getNodeById?.(Number(id));
        if (!node) return null;
    }
    return node;
}

function isCoco(node) {
    return NODE_NAMES.has(node?.comfyClass || node?.type);
}

function inputConnected(node, i) {
    if (typeof node.isInputConnected === "function") return node.isInputConnected(i);
    return node.inputs[i]?.link != null;
}

function outputConnected(node, i) {
    if (typeof node.isOutputConnected === "function") return node.isOutputConnected(i);
    return !!node.outputs[i]?.links?.length;
}

function inputIndex(node, name) {
    return (node.inputs || []).findIndex((x) => x.name === name);
}

// Whether a widget is fed by a wire, its own box then being ignored.
function isWired(node, name) {
    const i = inputIndex(node, name);
    return i >= 0 && inputConnected(node, i);
}

// A widget the node draws but never sends. TWO flags are needed, because the
// frontend reads a different one on each path:
//   - the workflow serializer skips `widget.serialize === false` (widgets_values);
//   - graphToPrompt, which builds what the backend runs, skips only
//     `widget.options.serialize === false`.
// Setting just the first one leaves the widget in the prompt's `inputs`, and the
// backend hashes EVERY key of `inputs` into the execution cache signature
// (comfy_execution/caching.py). `generated_text` holds a different prompt after
// every run, so the node's signature changed on every queue and the LLM was
// called again - a fixed seed could not cache it. Set both, always.
function dontSerialize(w) {
    if (!w) return w;
    w.serialize = false;
    w.options = w.options || {};
    w.options.serialize = false;
    return w;
}

// ComfyUI's own multiline box, added at run time or for display. Never
// serialized: widgets_values is positional, so one extra entry there would
// shift every saved workflow by a slot.
function addBox(node, name) {
    const make = app.widgets?.STRING ??
        globalThis.comfyAPI?.widgets?.ComfyWidgets?.STRING;
    return dontSerialize(make(node, name, ["STRING", { multiline: true }], app).widget);
}

function readonlyBox(node, name) {
    const known = getWidget(node, name);
    if (known) return known;
    const w = addBox(node, name);
    const el = w.element || w.inputEl;
    if (el) {
        el.readOnly = true;
        el.style.opacity = "0.85";
    }
    w.options.read_only = true;      // Nodes 2.0 draws its own box
    return w;
}

// ------------------------------------------------------------ talking to people
function toast(severity, summary, detail) {
    try {
        app.extensionManager.toast.add({ severity, summary, detail, life: 8000 });
    } catch (e) {
        console.warn("[coco]", summary, detail);
    }
}

// ComfyUI's own dialogs. The browser's prompt() and confirm() freeze the page,
// and do not exist in the desktop app; they only serve an older frontend.
async function askText(title, message, defaultValue) {
    const dialog = app.extensionManager?.dialog;
    if (typeof dialog?.prompt === "function") {
        return dialog.prompt({ title, message, defaultValue });
    }
    return window.prompt(title + "\n\n" + message, defaultValue);
}

async function askYes(title, message) {
    const dialog = app.extensionManager?.dialog;
    if (typeof dialog?.confirm === "function") {
        return (await dialog.confirm({ title, message })) === true;
    }
    return window.confirm(title + "\n\n" + message);
}

// Runs `done` once a typed value is final. The classic canvas reports finished
// texts only, but Nodes 2.0 reports every keystroke: half an address is not
// worth a request, and half a key must not be taken for one.
function whenTyped(node, names, done) {
    let timer = null;
    const check = () => {
        const el = document.activeElement;
        const typing = /^(INPUT|TEXTAREA)$/.test(el?.tagName || "") &&
            names.some((n) => el.value === String(getWidget(node, n)?.value ?? ""));
        if (typing) timer = setTimeout(check, 400);
        else done();
    };
    for (const name of names) {
        const w = getWidget(node, name);
        if (!w) continue;
        const orig = w.callback;
        w.callback = function () {
            const r = orig?.apply(this, arguments);
            clearTimeout(timer);
            timer = setTimeout(check, 400);
            return r;
        };
    }
}

// ------------------------------------------------------------------- API key
// What the api_key box holds is saved with the workflow and written into every
// image. So a real key does not stay there: ComfyUI keeps it, for the address
// it was typed for (store.py), and the box gets a placeholder that means
// nothing elsewhere, "(saved key #3f9a2c1b)". This also keeps the key out of
// the addresses requested below.
const PLACEHOLDER_RE = /^\(saved key #[0-9a-f]{8}\)$/;
// Values ComfyUI said are no secret: "lm-studio", "none"...
const harmlessKeys = new Set([""]);

// The address the node will call: its own box, or the text of the node wired
// into it. "" when that node is not one a text can be read from.
function addressOf(node) {
    if (!isWired(node, "base_url")) {
        return String(getWidget(node, "base_url")?.value || DEFAULT_URL).trim();
    }
    const from = node.getInputNode?.(inputIndex(node, "base_url"));
    const texts = (from?.widgets || []).map((w) => w.value)
        .filter((v) => typeof v === "string");
    return texts.length === 1 ? texts[0].trim() : "";
}

// Requests on their way, one per key: a node asks from several places at once.
const keyJobs = new Map();

async function placeholderFor(base, key) {
    const r = await api.fetchApi("/llm_prompt_studio/key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ base_url: base, key }),
    });
    if (!r.ok) throw new Error("HTTP " + r.status);
    return (await r.json()).placeholder;
}

// Puts a real key away; returns what may be shown, saved and sent instead.
async function storeKey(node) {
    const w = getWidget(node, "api_key");
    const key = String(w?.value ?? "").trim();
    if (!w || harmlessKeys.has(key) || PLACEHOLDER_RE.test(key)) return key;
    const base = addressOf(node);
    const id = base + "\n" + key;
    try {
        if (!keyJobs.has(id)) {
            keyJobs.set(id, placeholderFor(base, key).finally(() => keyJobs.delete(id)));
        }
        const placeholder = await keyJobs.get(id);
        if (placeholder === key) harmlessKeys.add(key);
        // Typed over in the meantime: the newer value makes its own request.
        else if (String(w.value ?? "").trim() === key) {
            w.value = placeholder;
            redraw();
        }
        return placeholder;
    } catch (e) {
        // Still in the box; the server takes it out of whatever is queued.
        console.warn("[coco] could not put the API key away:", e);
        return "";
    }
}

// ------------------------------------------------------------- server status
// Green = the LLM answers at base_url, red = it does not, orange = it answers
// but refuses the API key, grey = not asked, or the LLM is switched off. Polled,
// so it turns red BEFORE a run, not only after one.
const STATUS_EVERY_MS = 10000;
const STATUS = {
    online: ["#3ddc84", "LLM online"],
    refused: ["#ffa62b", "API key refused"],
    offline: ["#ff4d4d", "LLM offline"],
    off: ["#888888", "LLM off"],
    unknown: ["#888888", ""],
};
// One request per address and per round, however many nodes point at it.
const statusCache = new Map();
const modelsCache = new Map();

function shared(cache, base, key, force, ask) {
    const id = base + "\n" + key;
    const hit = cache.get(id);
    if (!force && hit && Date.now() - hit.at < STATUS_EVERY_MS - 500) return hit.promise;
    const query = new URLSearchParams({ base_url: base, api_key: key });
    const promise = ask(query);
    cache.set(id, { at: Date.now(), promise });
    return promise;
}

function serverStatus(base, key, force) {
    return shared(statusCache, base, key, force, (query) =>
        getJson("/llm_prompt_studio/status?" + query)
            .then((d) => (!d.online ? "offline" : d.error ? "refused" : "online"))
            .catch(() => "unknown"));     // ComfyUI itself unreachable
}

function setStatus(node, status) {
    if (status === node._cocoStatus) return;
    node._cocoStatus = status;
    if (node._cocoStatusHolder) node._cocoStatusHolder.value = status;
    redraw();
}

async function refreshStatus(node, force = false) {
    const off = () => getWidget(node, "enabled")?.value === false;
    if (off()) return setStatus(node, "off");
    const key = await storeKey(node);
    const base = addressOf(node);
    const status = base ? await serverStatus(base, key, force) : "unknown";
    // Switched off, or sent elsewhere, while the server was thinking about it.
    if (!off() && addressOf(node) === base) setStatus(node, status);
}

let statusTimer = null;
function startStatusPolling() {
    statusTimer ??= setInterval(() => {
        if (document.visibilityState !== "visible") return;
        for (const node of allNodes()) if (isCoco(node)) refreshStatus(node);
    }, STATUS_EVERY_MS);
}

// The dot is drawn on the title bar by the classic canvas (onDrawForeground).
// Nodes 2.0 never calls that, but shows a node's badges. It redraws one when a
// widget value it read changes, hence the holder: a button, whose value is
// neither shown nor saved.
function addStatusBadge(node, holder) {
    node._cocoStatusHolder = holder;
    holder.value = node._cocoStatus;
    const Badge = globalThis.LGraphBadge ?? globalThis.LiteGraph?.LGraphBadge;
    if (typeof Badge !== "function" || !Array.isArray(node.badges)) return;
    node.badges.push(() => {
        const [color, text] = STATUS[holder.value] ?? STATUS.unknown;
        const shown = globalThis.LiteGraph?.vueNodesMode && text;
        return new Badge({
            text: shown ? "● " + text : "", fgColor: color, bgColor: "transparent",
        });
    });
}

function drawStatus(node, ctx) {
    const [color, text] = STATUS[node._cocoStatus] ?? STATUS.unknown;
    const h = globalThis.LiteGraph?.NODE_TITLE_HEIGHT || 30;
    const x = node.size[0] - h / 2;
    ctx.save();
    ctx.beginPath();
    ctx.arc(x, -h / 2, 5, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(0, 0, 0, 0.5)";
    ctx.stroke();
    if (node._cocoStatus === "refused") {   // orange does not speak for itself
        ctx.font = "12px sans-serif";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillStyle = color;
        ctx.fillText(text, x - 12, -h / 2);
    }
    ctx.restore();
}

// -------------------------------------------------------------- model combo
// `model` is a STRING on the backend and stays one: a saved workflow may name a
// model the server is not serving right now, and an empty value is the "use
// whatever is loaded" mode. The dropdown is not a widget added next to it - a
// second widget cannot be put THERE anyway. widgets_values is saved indexed by
// widget position but reloaded by counting the serialized ones, so a
// non-serialized widget inserted among them writes a hole that shifts every
// saved workflow by a slot; and appending it at the bottom of the node is where
// nobody found it. So the text widget is swapped for a real combo IN ITS OWN
// SLOT: same name, same position, same serialization - nothing shifts, and a
// workflow saved before this change reloads with its typed name selected.
//
// Setting `type = "combo"` on the existing widget does NOT work: the frontend
// binds the renderer to the widget class at construction, so it keeps drawing a
// text field. Only a widget built by addWidget("combo", ...) is drawn as one.
const PICK_AUTO = "(auto) use the loaded model";
const PICK_TYPE = "✏️ type a name…";
// Both are sent as the model name when picked; the backend reads them as "auto"
// (AUTO_MODEL in llm_server.py). No value mapping to get wrong on the way out.

function modelWidget(node) {
    return getWidget(node, "model");
}

// Every entry the dropdown should offer, current value included so a forced
// name the server is not serving right now stays visible and selectable.
function modelValues(node, served) {
    const cur = String(modelWidget(node)?.value ?? "").trim();
    const names = new Set([PICK_AUTO, ...(served || [])]);
    if (cur) names.add(cur);
    names.delete(PICK_TYPE);
    return [...names, PICK_TYPE];
}

// An empty value is what every workflow saved before the dropdown holds, and
// what the node def defaults to: show it as the auto entry rather than blank.
function normalizeModel(node) {
    const w = modelWidget(node);
    if (!w) return;
    const cur = String(w.value ?? "").trim();
    if (!cur || cur === PICK_TYPE) w.value = PICK_AUTO;
    w._last = w.value;
    w.options = w.options || {};
    w.options.values = modelValues(node, w.options.values);
}

// Typing a name by hand, for a model the address does not list - or does not
// list yet. The box opens on the name in use: it is edited, not retyped.
async function typeModelName(combo) {
    await null;     // the frontend may write the picked entry after this callback
    combo.value = combo._last || PICK_AUTO;
    const typed = await askText(
        "Model name",
        "The name the server knows it by. Leave it empty to go back to (auto).",
        combo._last && combo._last !== PICK_AUTO ? combo._last : ""
    );
    if (typed === null || typed === undefined) return;      // cancelled
    const name = typed.trim();
    // Above the 'type a name' entry, so that one stays last.
    if (name && !combo.options.values.includes(name)) {
        combo.options.values = [
            ...combo.options.values.filter((v) => v !== PICK_TYPE), name, PICK_TYPE];
    }
    combo.value = combo._last = name || PICK_AUTO;
    redraw();
}

function swapModelToCombo(node) {
    const old = modelWidget(node);
    if (!old || old.type === "combo") return old;
    const i = node.widgets.indexOf(old);
    try {
        const combo = node.addWidget(
            "combo",
            "model",
            String(old.value ?? "").trim() || PICK_AUTO,
            (v) => {
                if (v === PICK_TYPE) typeModelName(combo);
                else combo._last = v;
            },
            { values: [PICK_AUTO, PICK_TYPE], tooltip: old.options?.tooltip }
        );
        node.widgets.pop();              // addWidget appends; we want the old slot
        node.widgets.splice(i, 1, combo);
        combo._last = combo.value;
        old.onRemove?.();
        return combo;
    } catch (e) {
        console.warn("[coco] could not turn 'model' into a dropdown:", e);
        return old;
    }
}

// Re-read the list of models. `asked`: by the button, so say what came of it.
async function refreshModels(node, { force = false, asked = false } = {}) {
    const w = modelWidget(node);
    if (!w) return;
    const key = await storeKey(node);
    const base = addressOf(node);
    if (!base) return;
    const data = await shared(modelsCache, base, key, force || asked, (query) =>
        getJson("/llm_prompt_studio/models?" + query)
            .catch((e) => ({ models: [], error: String(e) })));
    if (addressOf(node) !== base) return;       // changed while waiting
    const served = Array.isArray(data.models) ? data.models : [];
    w.options = w.options || {};
    w.options.values = modelValues(node, served);
    w._last = w.value;
    redraw();
    if (!asked) return;
    if (served.length) {
        toast("info", served.length + (served.length > 1 ? " models" : " model"),
              base + "\n(auto) stands for: " + (data.suggested || "?"));
    } else {
        toast("warn", "No model list", base + "\n" + (data.error || ""));
    }
}

// -------------------------------------------------------------------- cards
let TEMPLATES = {};
let LEGACY_NAMES = {};
let loadingTemplates = null;

function loadTemplates() {
    loadingTemplates ??= Promise.all([
        getJson("/llm_prompt_studio/templates"),
        getJson("/llm_prompt_studio/legacy_names"),
    ]).then(([cards, names]) => {
        TEMPLATES = cards;
        LEGACY_NAMES = names;
    }).catch((e) => {
        loadingTemplates = null;
        console.warn("[coco] could not load templates:", e);
    });
    return loadingTemplates;
}

function fingerprint(text) {
    let h = 0x811c9dc5;
    for (let i = 0; i < text.length; i++) {
        h = Math.imul(h ^ text.charCodeAt(i), 0x01000193);
    }
    return (h >>> 0).toString(16);
}

// Whether the system_prompt box holds something its user wrote: not a card of
// today, and not the text this file last put there (a card of an older version).
function cardIsYours(node) {
    const text = String(getWidget(node, "system_prompt")?.value ?? "");
    return !!text.trim() &&
        node.properties?.cocoCard !== fingerprint(text) &&
        !Object.values(TEMPLATES).includes(text);
}

async function loadCard(node) {
    await loadTemplates();
    const box = getWidget(node, "system_prompt");
    const target = () => getWidget(node, "target_model")?.value;
    if (!box || TEMPLATES[target()] == null || box.value === TEMPLATES[target()]) return;
    if (cardIsYours(node) && !(await askYes(
        "Replace your card?",
        "The system_prompt box holds a text that is not one of coco's cards. " +
        "Replace it with the card of \"" + target() + "\"? Your text will be lost."
    ))) return;
    const card = TEMPLATES[target()];
    if (card == null) return;
    box.value = card;
    node.properties = node.properties || {};
    node.properties.cocoCard = fingerprint(card);
    redraw();
}

// ----------------------------------------------------------------- node size
// What a new node gets on top of the height it needs: 40 px for each of the
// three boxes on show, whose least height only holds a few lines.
const ROOM_TO_READ = 120;

// The least height the node needs. Nodes 2.0 folds the advanced settings on its
// own (see foldAdvanced), but computeSize() still counts their rows.
function neededHeight(node) {
    let h = node.computeSize()[1];
    if (globalThis.LiteGraph?.vueNodesMode && !node.showAdvanced) {
        const row = (globalThis.LiteGraph.NODE_WIDGET_HEIGHT || 20) + 4;
        h -= row * node.widgets.filter((w) => w.options?.advanced && !w.hidden).length;
    }
    return h;
}

function fitHeight(node, spare = 0) {
    node.setSize([node.size[0], neededHeight(node) + spare]);
    redraw();
}

// Add or remove a socket or a box: the frontend then makes sure that everything
// fits, but in Nodes 2.0 it counts the folded settings too, and the node jumped
// to twice its height. It keeps its own here, unless it really needs more.
function keepHeight(node, change) {
    const height = node.size[1];
    const r = change();
    const h = Math.max(height, neededHeight(node));
    if (Math.abs(h - node.size[1]) >= 1) node.setSize([node.size[0], h]);
    redraw();
    return r;
}

// Show or hide some rows: the node gains or loses their height, no more. The
// size its user gave it is kept.
function resizeAround(node, change) {
    const before = neededHeight(node);
    change();
    const after = neededHeight(node);
    const h = Math.max(after, node.size[1] + after - before);
    if (Math.abs(h - node.size[1]) >= 1) node.setSize([node.size[0], h]);
    redraw();
}

// ------------------------------------------------------------------ story sheet
// story_sheet is a real, serialized widget: the backend reads it as the story so
// far and each run sends back the updated one, written here into the same box.
// That is the whole persistence - the story is saved with the workflow, and the
// user can read and correct it. One step of undo is kept, for the run that
// changed what it should not have (and for a 'new story' clicked by mistake).
function setStorySheet(node, text) {
    const w = getWidget(node, "story_sheet");
    if (!w) return;
    const next = String(text ?? "");
    if (next === String(w.value ?? "")) return;
    node._prevSheet = String(w.value ?? "");
    w.value = next;
    redraw();
}

// ----------------------------------------------------------- folded settings
// coco declares its rarely-touched settings "advanced" (nodes.py, _FOLDED).
// Nodes 2.0 and the side panel fold those by themselves, behind their own
// "show advanced" button. The classic canvas does not: it draws nothing for
// them but still lays out their rows, which leaves holes in the node. So on the
// classic canvas they are hidden instead - a hidden widget gives its row back -
// and a button shows them again. They stay in the workflow and in what is sent
// to the backend either way: hiding only concerns the drawing. Whether they are
// shown is kept in node.properties, which the workflow saves.
function foldAdvanced(node) {
    const folded = (node.widgets || []).filter((w) => w.options?.advanced);
    if (!folded.length) return;
    const shown = () => !!node.properties?.cocoShowAdvanced;
    const apply = () => {
        const classic = !globalThis.LiteGraph?.vueNodesMode;
        for (const w of folded) w.hidden = classic && !shown();
        btn.hidden = !classic;
        btn.label = shown()
            ? "⚙ Hide the advanced settings"
            : "⚙ Show the advanced settings (" + folded.length + ")";
        redraw();
    };
    const btn = dontSerialize(node.addWidget("button", "advanced settings", null, () => {
        node.properties = node.properties || {};
        node.properties.cocoShowAdvanced = !shown();
        resizeAround(node, apply);
    }));
    // A saved workflow restores node.properties after this runs.
    node._cocoApplyFold = apply;
    apply();
}

// Nodes 2.0 can be turned on and off without reloading the page. The nodes of
// every open tab then change ways of folding, and keep the spare height they had.
function followNodesMode() {
    app.ui?.settings?.addEventListener?.("Comfy.VueNodes.Enabled.change", () => {
        const tabs = app.extensionManager?.workflow?.openWorkflows || [];
        const graphs = new Set([rootGraph(), ...tabs.map((t) => t.graph)]);
        // Measured now: the frontend has not changed over yet.
        const spare = [...graphs].filter(Boolean).flatMap((g) => allNodes(g))
            .filter((n) => isCoco(n) && n._cocoApplyFold)
            .map((n) => [n, Math.max(0, n.size[1] - neededHeight(n))]);
        setTimeout(() => {
            for (const [node, height] of spare) {
                node._cocoApplyFold();
                fitHeight(node, height);
            }
        }, 100);
    });
}

// The story sheet and its two buttons are of no use while story mode
// is off, so they are hidden then. Hidden, not emptied: the sheet keeps its
// text, is saved with the workflow and still reaches the backend.
function foldStory(node, buttons) {
    const sw = getWidget(node, "story_mode");
    if (!sw) return;
    const apply = () => {
        for (const w of [getWidget(node, "story_sheet"), ...buttons]) {
            if (w) w.hidden = !sw.value;
        }
        redraw();
    };
    const orig = sw.callback;
    sw.callback = function () {
        const r = orig?.apply(this, arguments);
        resizeAround(node, apply);
        return r;
    };
    node._cocoApplyStory = apply;
    apply();
}

// ------------------------------------------------------------- resizable boxes
// ComfyUI pins .comfy-multiline-input to `resize: none` AND recomputes the
// textarea height from the widget layout on every redraw, so showing the
// browser's handle is only half the job: without the second half the next
// redraw undoes the drag. options.getMinHeight/getMaxHeight are what a DOM
// widget's computeLayoutSize reads, so feeding the dragged height back through
// them is what makes the new size stick - and grows the node instead of
// overflowing it.
//
// The reserved height is NOT the height of the textarea: the frontend draws the
// widget's box at `computedHeight - 2 * margin` and stretches the element to
// fill it (h-full). Reporting the raw dragged height therefore leaves the
// element 2 * margin taller than the box it sits in, and that overflow is
// exactly what covered the widgets underneath.
const MIN_BOX_HEIGHT = 60;
const DEFAULT_WIDGET_MARGIN = 10;
// Hidden most of the time, see dropFalseHeights.
const HIDDEN_BOXES = new Set(["story_sheet", "sequence_sheet", "generated_text"]);

// Heights live in node.properties, which litegraph serializes on its own.
// Never widgets_values: that array is positional, and one extra entry would
// shift every saved workflow by a slot.
function saveHeight(node, name, height) {
    node.properties = node.properties || {};
    node.properties.boxHeights = { ...node.properties.boxHeights, [name]: height };
}

function makeResizable(node, w) {
    try {
        // .element is the textarea itself (no wrapper); .inputEl is its
        // deprecated alias, kept only for older frontends.
        const el = w?.element || w?.inputEl;
        if (!el || el.tagName !== "TEXTAREA" || el.dataset.cocoResize) return;
        el.dataset.cocoResize = "1";
        el.style.resize = "vertical";
        el.style.overflowY = "auto";
        el.style.minHeight = MIN_BOX_HEIGHT + "px";

        // A DOM widget is laid out through computeLayoutSize, which reads these
        // two options; a legacy canvas widget goes through computeSize instead.
        // Until the user has actually dragged, only the minimum is answered -
        // the element never gets smaller than it, so less room would have it
        // cover the row below. Claiming a maximum as well would take the box out
        // of the frontend's own distribution of the space there is.
        w.options = w.options || {};
        const margin = typeof w.margin === "number" ? w.margin : DEFAULT_WIDGET_MARGIN;
        const least = MIN_BOX_HEIGHT + 2 * margin;
        const origMin = w.options.getMinHeight?.bind(w.options);
        const origMax = w.options.getMaxHeight?.bind(w.options);
        // _cocoBox = what the layout must reserve (margins included);
        // _cocoHeight = the textarea itself, for the legacy canvas path, which
        // has no margin to account for.
        w.options.getMinHeight = () => w._cocoBox || Math.max(origMin?.() || 0, least);
        w.options.getMaxHeight = () => w._cocoBox || origMax?.();
        if (typeof w.computeSize === "function") {
            const origSize = w.computeSize.bind(w);
            w.computeSize = (width) =>
                w._cocoHeight ? [width, w._cocoHeight] : origSize(width);
        }
        const reserve = (h) => {
            w._cocoHeight = h;
            // + the two margins the frontend subtracts again when it draws the
            // box, so the box ends up exactly as tall as the textarea.
            w._cocoBox = h + 2 * margin;
        };

        // A saved height is already part of the saved size of the node: it is
        // reserved again, and the node is left alone.
        let last = node.properties?.boxHeights?.[w.name] || 0;
        if (last) {
            reserve(last);
            el.style.height = last + "px";
        }

        // Grow the NODE by exactly what the box gained: asking for its computed
        // minimum instead would shrink a node the user had made taller. The
        // relayout resizes the element right back, firing the observer again -
        // comparing against the last height we caused stops the loop.
        new ResizeObserver(() => {
            const now = Math.round(el.offsetHeight);
            if (!now) return;               // hidden, or not on screen
            if (!el.style.height) {
                // Only a drag writes a height on the element: this one is the
                // layout's doing.
                last = now;
                return;
            }
            const h = Math.max(MIN_BOX_HEIGHT, now);
            const delta = h - (last || h);
            if (Math.abs(delta) < 2 && w._cocoHeight) return;
            last = h;
            reserve(h);
            saveHeight(node, w.name, h);
            node.setSize([node.size[0], node.size[1] + delta]);
            redraw();
        }).observe(el);
    } catch (e) {
        console.warn("[coco] could not make", w?.name, "resizable:", e);
    }
}

// Every multiline box of the node, including ones added later (generated_text).
function makeAllResizable(node) {
    for (const w of node.widgets || []) makeResizable(node, w);
}

// Earlier versions mistook a box that was not on screen for one dragged down to
// the smallest height: each reopening made the node 60 px taller per box, and
// left the boxes themselves stuck at 60. Those marks are thrown away. Returns
// whether the node was left with empty space under boxes that could not use it.
function dropFalseHeights(node) {
    const saved = node.properties?.boxHeights;
    if (!saved) return false;
    let stuck = false;
    for (const [name, h] of Object.entries(saved)) {
        if (h !== MIN_BOX_HEIGHT) continue;
        delete saved[name];
        if (!HIDDEN_BOXES.has(name)) stuck = true;
    }
    if (!Object.keys(saved).length) delete node.properties.boxHeights;
    return stuck;
}

// A box added by a run: resizable like the others, and with room to be read.
function showText(node, name, text) {
    return keepHeight(node, () => {
        const w = readonlyBox(node, name);
        w.value = text;
        makeResizable(node, w);
        return w;
    });
}

// ------------------------------------------------------- growing image slots
// The node declares eight picture sockets (nodes.py, MAX_PICTURES) so it still
// works without this file, but eight is a pool, not a ceiling: here the node
// shows exactly ONE empty socket after the last filled one, and grows another
// the moment that one is taken. They are the last sockets of the node, so a
// socket added at the end lands right under the others. The backend resolves any
// image_N it is sent (_PictureSlots in nodes.py), so the numbering may run as
// high as you connect.
//
// Socket 1 is named "image", not "image_1": that is the name the node shipped
// with, and a workflow saved before this change still carries it.
const PICTURE_RE = /^image(?:_(\d+))?$/;

function pictureIndex(name) {
    const m = PICTURE_RE.exec(name || "");
    if (!m) return 0;
    return m[1] ? parseInt(m[1], 10) : 1;
}

function pictureTooltip(n) {
    return (
        "Extra reference image. Connected images are numbered in socket order, " +
        "so this one reaches the LLM as <Picture " + n + "> when every socket " +
        "above it is used too. Filling it grows another socket."
    );
}

// A wire belongs to a socket POSITION, not to the socket: the frontend files
// every link under (node, input index), and input.link is read back from that
// index. So input objects must never be moved around by hand - this file used
// to lift image_9 back up under image_8 by splicing node.inputs, which left
// every wire below it on the socket one step further down: seed landed on
// max_tokens, user_prompt on system_prompt. Sockets are only ever added with
// addInput() (at the very end, where a reload puts them too) and removed with
// removeInput(), the two calls that move the wires along with them.
function syncPictureSlots(node) {
    try {
        if (!node.inputs) return;
        let filled = 0;
        node.inputs.forEach((inp, i) => {
            const n = pictureIndex(inp.name);
            if (n && inputConnected(node, i)) filled = Math.max(filled, n);
        });
        // One free socket after the last filled one, and not one more.
        const want = filled + 1;

        keepHeight(node, () => {
            // Trailing empties go, from the bottom up so the indices stay valid.
            // A hole in the middle stays: the node numbers the pictures by the
            // sockets that carry one, so image + image_3 is still <Picture 1>
            // and <Picture 2>, and removing the gap would move a wire the user
            // made.
            for (let i = node.inputs.length - 1; i >= 0; i--) {
                const n = pictureIndex(node.inputs[i].name);
                if (n > 1 && n > want && !inputConnected(node, i)) node.removeInput(i);
            }

            let highest = 0;
            for (const inp of node.inputs) {
                highest = Math.max(highest, pictureIndex(inp.name));
            }
            for (let n = highest + 1; n <= want; n++) {
                node.addInput("image_" + n, "IMAGE", { tooltip: pictureTooltip(n) });
            }
        });
    } catch (e) {
        console.warn("[coco] could not grow the image slots:", e);
    }
}

// ---------------------------------------------------------- sequence outputs
// The backend declares prompt_2 .. prompt_16 after the three historical outputs
// (nodes.py, MAX_VIDEOS). Like the picture sockets, they are shown one at a
// time: every wired one, plus ONE free one after the last wired. Only the end
// of the list is ever trimmed or grown, so each output keeps the position the
// backend gives it - a wire belongs to a position. Wiring prompt_2 or above to
// a node that runs is what turns sequence mode on (the backend checks it).
const MAX_VIDEOS = 16;
const VIDEO_RE = /^prompt_(\d+)$/;

function videoIndex(name) {
    if (name === "prompt") return 1;
    const m = VIDEO_RE.exec(name || "");
    return m ? parseInt(m[1], 10) : 0;
}

// The videos whose output carries a wire.
function wiredVideos(node) {
    return (node.outputs || [])
        .map((out, i) => (outputConnected(node, i) ? videoIndex(out.name) : 0))
        .filter((n) => n > 0);
}

function syncPromptOutputs(node) {
    try {
        if (!Array.isArray(node.outputs)) return;
        const want = Math.min(MAX_VIDEOS, Math.max(1, ...wiredVideos(node)) + 1);
        keepHeight(node, () => {
            for (let i = node.outputs.length - 1; i >= 3; i--) {
                if (videoIndex(node.outputs[i].name) <= want || outputConnected(node, i)) break;
                node.removeOutput(i);
            }
            let highest = 1;
            for (const out of node.outputs) {
                highest = Math.max(highest, videoIndex(out.name));
            }
            for (let n = highest + 1; n <= want; n++) {
                node.addOutput("prompt_" + n, "STRING", {
                    tooltip: "Sequence: the prompt of video " + n + ". Wire it to " +
                        "turn sequence mode on - one prompt per wired video.",
                });
            }
        });
    } catch (e) {
        console.warn("[coco] could not grow the prompt outputs:", e);
    }
}

// How many videos are wired to a node that is on. Mode 2 = muted (Ctrl+M), 4 =
// bypassed (Ctrl+B). Only the node at the end of the wire is looked at here;
// the backend follows the whole branch.
function liveVideos(node) {
    return (node.outputs || []).filter((out, i) => {
        if (!videoIndex(out.name) || !outputConnected(node, i)) return false;
        const targets = node.getOutputNodes?.(i);
        // None to be found: the wire leaves the subgraph.
        return !targets?.length || targets.some((t) => t.mode !== 2 && t.mode !== 4);
    }).length;
}

function inSequence(node) {
    return wiredVideos(node).some((n) => n >= 2);
}

// The sequence sheet: bible, plan and every prompt of the sequence. It lives
// in node.properties - saved with the workflow, read by the backend from the
// workflow ComfyUI hands it - and NOT in a widget: a widget is an input, and an
// input changing after every run would make ComfyUI render every video again
// on the next queue. The box only shows it and lets it be edited.
//
// `plan` goes with it: the signature of the request the plan was made from.
// While it matches, redoing one video does not pay for a new plan.
function setSequenceSheet(node, text, plan) {
    node.properties = node.properties || {};
    node.properties.cocoSequence = String(text ?? "");
    if (plan) node.properties.cocoSequencePlan = plan;
    else delete node.properties.cocoSequencePlan;
    const w = getWidget(node, "sequence_sheet");
    if (w && w.value !== node.properties.cocoSequence) w.value = node.properties.cocoSequence;
    redraw();
}

function sequenceLabel(node) {
    const live = liveVideos(node);
    return "🆕 New sequence (empty the sheet) · " + live + " video" +
        (live === 1 ? "" : "s") + " wired";
}

function buildSequence(node) {
    const box = addBox(node, "sequence_sheet");
    const hint = "Sequence sheet - written by the node: the bible " +
        "(characters, places, style), the plan of each video and every " +
        "prompt. Edit it to fix something; empty it to start a new sequence.";
    box.options.placeholder = hint;
    const el = box.element || box.inputEl;
    if (el) el.placeholder = hint;
    // The box is only a view of the property, whichever way it is edited: the
    // textarea of the classic canvas, or the one Nodes 2.0 draws.
    const keep = (text) => {
        node.properties = node.properties || {};
        node.properties.cocoSequence = String(text ?? "");
    };
    el?.addEventListener("input", () => keep(el.value));
    const orig = box.callback;
    box.callback = function (v) {
        const r = orig?.apply(this, arguments);
        keep(v);
        return r;
    };
    const btn = dontSerialize(node.addWidget("button", "new sequence", null,
        () => setSequenceSheet(node, "")));
    btn.label = sequenceLabel(node);
    node._cocoSeqBtn = btn;
    btn._cocoGroup = "sequence";
    const apply = () => {
        const on = inSequence(node);
        // rewrite_videos only means something in sequence mode.
        for (const w of [box, btn, getWidget(node, "rewrite_videos")]) {
            if (w) w.hidden = !on;
        }
        btn.label = sequenceLabel(node);
        const saved = node.properties?.cocoSequence;
        if (typeof saved === "string" && box.value !== saved) box.value = saved;
        redraw();
    };
    node._cocoApplySequence = apply;
    apply();
}

// ------------------------------------------------------- results of the runs
// ComfyUI hands a result to its node only while its workflow is on screen. An
// LLM takes its time, so people switch tabs - and the story sheet that came
// back meanwhile was lost: the next image started from the old one. So every
// result is noted here, and given to its node when its tab comes back.
const RESULTS = new Map();  // "prompt id|node" -> { workflow, node, output, shown }
// The runs already announced: a cached result is the same run, sent once more.
const told = new Set();

function noteResult(detail) {
    const run = detail?.output?.coco_run?.[0];
    if (!run?.id) return;
    const node = String(detail.node ?? run.node);
    RESULTS.set(detail.prompt_id + "|" + node, {
        // The workflow that was queued. An older ComfyUI does not tell: what the
        // run itself says is then right, unless it comes from the cache - it may
        // have been computed for a copy of this workflow.
        workflow: detail.workflow_id || (told.has(run.id) ? "" : run.workflow),
        node, output: detail.output, shown: false,
    });
    if (RESULTS.size > 100) RESULTS.delete(RESULTS.keys().next().value);
    setTimeout(showWaitingResults, 300);
}

function resultOf(output) {
    for (const r of RESULTS.values()) if (r.output === output) return r;
    return undefined;
}

// Some frontends hand a result to whichever node has that number in the tab on
// screen. It counts as somebody else's only if its workflow is open in another
// tab: saving under a new name may have changed the id of this one.
function belongsElsewhere(result) {
    const here = rootGraph()?.id;
    if (!result?.workflow || !here || result.workflow === here) return false;
    const tabs = app.extensionManager?.workflow;
    return (tabs?.openWorkflows || []).some((t) =>
        t !== tabs.activeWorkflow && t.activeState?.id === result.workflow);
}

function showResult(node, out) {
    const result = resultOf(out);
    if (result) result.shown = true;
    const run = out.coco_run?.[0]?.id;
    const again = told.has(run);
    if (run) told.add(run);

    if (!again) {
        // A stand-in went down the graph instead of a fresh prompt: say so
        // where it cannot be missed, the preview alone is easy to overlook.
        if (out.llm_offline) {
            setStatus(node, "offline");
            toast("warn", "LLM offline", asText(out.llm_offline));
        } else if (out.llm_disabled) {
            setStatus(node, "off");
        } else if (out.text !== undefined) {
            setStatus(node, "online");
        }
        if (out.story_note) toast("warn", "Story mode", asText(out.story_note));
        for (const text of out.llm_warn || []) toast("warn", "coco", text);
        // About the settings, hence the same at every run: once is enough.
        node._cocoNoted ??= new Set();
        for (const text of out.llm_note || []) {
            if (!node._cocoNoted.has(text)) toast("info", "coco", text);
            node._cocoNoted.add(text);
        }
    }

    if (out.story_sheet !== undefined) setStorySheet(node, asText(out.story_sheet));
    // The sequence sheet is no input, so editing it does not make the node run:
    // a cached result coming back must not undo the edit.
    if (out.sequence_sheet !== undefined && (!run || run !== node.properties?.cocoRun)) {
        setSequenceSheet(node, asText(out.sequence_sheet), asText(out.sequence_plan));
        if (run) node.properties.cocoRun = run;
    }
    // The generated prompt (cleaned, no thinking), on the node itself.
    if (out.text !== undefined && out.text !== null) {
        showText(node, "generated_text", asText(out.text));
    }
    redraw();
}

// The results of the workflow on screen that no node was given yet: it was in
// another tab when they came, or ComfyUI did not know whose they were.
function showWaitingResults() {
    const here = rootGraph()?.id;
    const waiting = new Map();
    for (const result of RESULTS.values()) {
        if (result.shown || !result.workflow || result.workflow !== here) continue;
        const older = waiting.get(result.node);
        if (older) older.shown = true;
        waiting.set(result.node, result);
    }
    for (const result of waiting.values()) {
        const node = nodeAt(result.node);
        if (isCoco(node)) showResult(node, result.output);
    }
}

// Here rather than in setup(): this must be in place before ComfyUI's own
// listener, which calls onExecuted.
api.addEventListener("executed", (e) => noteResult(e.detail));
// The run stopped on a coco node: the reason is on screen, the dot must agree.
api.addEventListener("execution_error", (e) => {
    const node = NODE_NAMES.has(e.detail?.node_type) ? nodeAt(e.detail.node_id) : null;
    if (isCoco(node)) refreshStatus(node, true);
});

// ------------------------------------------------------------- colour groups
// Each setting is tinted by what it is about, so the node reads at a glance;
// the LLM switch is red. Colour only: the order of the widgets is what saved
// workflows go by, so it is never changed. Classic canvas only (Nodes 2.0
// draws its own widgets).
const GROUPS = {
    server: [59, 130, 246],      // the LLM server and how it is used
    writing: [168, 85, 247],     // what to write, and for which model
    sampling: [245, 158, 11],    // how the LLM writes
    memory: [34, 197, 94],       // chat history and story mode
    media: [20, 184, 166],       // how pictures, audio and video are read
    sequence: [236, 72, 153],    // sequence mode
    switch: [220, 38, 38],       // the LLM on/off switch
};
const GROUP_OF = {};
for (const [group, names] of Object.entries({
    server: ["base_url", "api_key", "model", "timeout", "no_think_model",
        "unload_after", "context_length", "context_slots", "on_llm_offline"],
    writing: ["target_model", "global_directives", "system_prompt",
        "user_prompt", "reference_map"],
    sampling: ["temperature", "top_p", "top_k", "min_p", "enable_min_p",
        "repeat_penalty", "enable_repeat_penalty", "max_tokens", "seed",
        "control_after_generate", "thinking", "strip_before_tag"],
    memory: ["keep_history", "max_history_turns", "reset_history",
        "story_mode", "story_sheet"],
    media: ["image_analysis_size", "audio_role", "video_stride",
        "video_max_frames", "video_frame_size", "video_fps", "video_role"],
    sequence: ["sequence_sheet", "rewrite_videos"],
    switch: ["enabled"],
})) for (const n of names) GROUP_OF[n] = group;

function parseColor(c) {
    const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(String(c || "").trim());
    if (!m) return null;
    const h = m[1].length === 3 ? m[1].replace(/./g, "$&$&") : m[1];
    return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
}

// The widget's own background, pulled toward the group colour: it follows
// the theme (light or dark) instead of replacing it.
function tint(rgb, amount) {
    const base = parseColor(globalThis.LiteGraph?.WIDGET_BGCOLOR) || [34, 34, 34];
    const mix = base.map((b, i) => Math.round(b + (rgb[i] - b) * amount));
    return `rgb(${mix.join(",")})`;
}

// ComfyUI setting: the group colours can be turned off; the red LLM switch
// always stays.
const COLOURS_SETTING = "LLMPromptStudio.ColourGroups";

function groupColoursOn() {
    try {
        const v = app.extensionManager?.setting?.get?.(COLOURS_SETTING) ??
            app.ui?.settings?.getSettingValue?.(COLOURS_SETTING);
        return v !== false;
    } catch (e) {
        return true;
    }
}

function tintWidget(w, coloursOn) {
    const group = w._cocoGroup || GROUP_OF[w.name];
    if (!group) return;
    const strong = group === "switch";
    const on = strong || coloursOn;
    const state = group + (on ? ":on" : ":off");
    if (w._cocoTinted === state) return;
    w._cocoTinted = state;
    const rgb = GROUPS[group];
    const el = w.element || w.inputEl;
    if (el?.style) {
        // A multiline box is an HTML element over the canvas.
        el.style.backgroundColor = on
            ? `color-mix(in srgb, rgb(${rgb.join(",")}) 14%, var(--comfy-input-bg, #222))`
            : "";
        el.style.borderLeft = on ? `3px solid rgb(${rgb.join(",")})` : "";
        return;
    }
    try {
        if (!on) {
            // Back to the frontend's own look.
            delete w.background_color;
            delete w.getOutlineColor;
            return;
        }
        Object.defineProperty(w, "background_color", {
            configurable: true,
            get: () => tint(rgb, strong ? 0.6 : 0.2),
        });
        const outline = `rgba(${rgb.join(",")}, ${strong ? 1 : 0.7})`;
        w.getOutlineColor = () => outline;
    } catch (e) { /* a widget of another kind: left as it is */ }
}

function tintWidgets(node) {
    if (globalThis.LiteGraph?.vueNodesMode) return;
    const coloursOn = groupColoursOn();
    for (const w of node.widgets || []) tintWidget(w, coloursOn);
}

// ------------------------------------------------------ reopening a workflow
// A saved node lists its inputs in the order they had on screen, and each link
// says which POSITION it lands on. On load, the frontend rebuilds the inputs in
// the node definition's order instead - picture sockets that had been trimmed
// come back in the middle, sockets added at run time go to the end - but it
// keeps the saved positions on the links. Any difference between the two
// orders moved wires onto the wrong sockets, and every save made it worse.
//
// So before the graph is built (beforeConfigureGraph), each saved node is
// rewritten in the very order the frontend is about to give it, and its links
// are pointed at the new positions. Inputs are matched by NAME, which is what
// the frontend itself goes by. The order is read off a throwaway node, so it
// is the real one rather than a guess at it.
let probing = false;
const definitions = new Map();

// { inputs, values }: a node's inputs, and the names of its saved values, both
// in the order the frontend gives them. null when it cannot be read.
function definitionOf(type) {
    if (definitions.has(type)) return definitions.get(type);
    let found = null;
    try {
        probing = true;
        const probe = globalThis.LiteGraph?.createNode(type);
        if (probe) {
            found = {
                inputs: (probe.inputs || []).map((i) => ({
                    name: i.name,
                    type: i.type,
                    widget: i.widget ? { name: i.widget.name } : undefined,
                })),
                values: (probe.widgets || []).filter((w) => w.serialize !== false)
                    .map((w) => w.name),
            };
        }
    } catch (e) {
        console.warn("[coco] could not read the input order:", e);
    } finally {
        probing = false;
    }
    definitions.set(type, found);
    return found;
}

function linkTarget(link) {
    return Array.isArray(link) ? [link[0], link[3]] : [link?.id, link?.target_id];
}

function setLinkSlot(link, slot) {
    if (Array.isArray(link)) link[4] = slot;
    else link.target_slot = slot;
}

function realignGraph(graph) {
    const byNode = new Map();
    for (const node of graph?.nodes || []) {
        if (!NODE_NAMES.has(node?.type) || !Array.isArray(node.inputs)) continue;
        const defined = definitionOf(node.type)?.inputs;
        if (!defined?.length) continue;
        const saved = new Map(node.inputs.map((inp) => [inp.name, inp]));
        const definedNames = new Set(defined.map((d) => d.name));
        const ordered = defined
            .map((d) => saved.get(d.name) ?? { ...d, link: null })
            .concat(node.inputs.filter((inp) => !definedNames.has(inp.name)));
        if (ordered.every((inp, i) => inp.name === node.inputs[i]?.name)) continue;
        const slots = new Map();
        ordered.forEach((inp, i) => {
            if (inp.link != null) slots.set(String(inp.link), i);
        });
        node.inputs = ordered;
        byNode.set(String(node.id), slots);
    }
    if (!byNode.size) return 0;
    let moved = 0;
    for (const link of graph.links || []) {
        const [id, target] = linkTarget(link);
        const slot = byNode.get(String(target))?.get(String(id));
        if (slot === undefined) continue;
        setLinkSlot(link, slot);
        moved++;
    }
    return moved;
}

// Cards get renamed now and then. A saved node is given today's name, or its
// dropdown would show one that is not in its list.
function renameCards(graph) {
    for (const node of graph?.nodes || []) {
        if (!NODE_NAMES.has(node?.type)) continue;
        // Newer frontends save the values a second time, by name.
        const named = node.widgets_values_named;
        if (LEGACY_NAMES[named?.target_model]) {
            named.target_model = LEGACY_NAMES[named.target_model];
        }
        if (!Array.isArray(node.widgets_values)) continue;
        const i = definitionOf(node.type)?.values.indexOf("target_model") ?? -1;
        const today = i < 0 ? undefined : LEGACY_NAMES[node.widgets_values[i]];
        if (today) node.widgets_values[i] = today;
    }
}

function repairWorkflow(graphData) {
    try {
        if (!graphData) return;
        let moved = 0;
        for (const graph of [graphData, ...(graphData.definitions?.subgraphs || [])]) {
            moved += realignGraph(graph);
            renameCards(graph);
        }
        if (moved) console.info("[coco] realigned %d wire(s) on reopening", moved);
    } catch (e) {
        console.warn("[coco] could not realign the saved wires:", e);
    }
}

// ------------------------------------------------------------- the node's life
// What waits for the node to be complete: dropped on the canvas, or read from
// a workflow with its values, properties and wires.
function settle(node) {
    normalizeModel(node);
    // A workflow using image_6 must have its wires back before the empty
    // sockets around them are trimmed, hence not earlier.
    syncPictureSlots(node);
    syncPromptOutputs(node);
    node._cocoApplyFold?.();
    node._cocoApplyStory?.();
    node._cocoApplySequence?.();
    makeAllResizable(node);
    if (!node._cocoLoaded) {
        // Brand-new: the card of its target model. A node from a workflow is
        // left as it was saved - an empty box means "always the preset".
        if (!String(getWidget(node, "system_prompt")?.value ?? "").trim()) loadCard(node);
        fitHeight(node, ROOM_TO_READ);
    } else if (node._cocoSavedHeight) {
        // Until its spare sockets were trimmed the node needed more room, and
        // the canvas may have given it some: back to the height it was saved
        // with - or to that of a new node, if that height was a mistake.
        const spare = Math.max(0, node._cocoSavedHeight - neededHeight(node));
        fitHeight(node, node._cocoStuck ? Math.min(spare, ROOM_TO_READ) : spare);
        node._cocoSavedHeight = node._cocoStuck = undefined;
    }
    refreshModels(node);
    refreshStatus(node);
}

function settleSoon(node) {
    clearTimeout(node._cocoTimer);
    node._cocoTimer = setTimeout(() => settle(node), 250);
}

function buildNode(node) {
    // Turn `model` into a dropdown, in its own slot. Done before configure()
    // runs, so a saved value lands straight in the combo.
    swapModelToCombo(node);

    const refreshBtn = dontSerialize(node.addWidget(
        "button", "🔄 Refresh the model list", null, () => {
            refreshModels(node, { asked: true });
            refreshStatus(node, true);
        }));
    refreshBtn._cocoGroup = "server";
    addStatusBadge(node, refreshBtn);

    // The LLM switch: the dot follows it straight away.
    const sw = getWidget(node, "enabled");
    if (sw) {
        const orig = sw.callback;
        sw.callback = function () {
            const r = orig?.apply(this, arguments);
            refreshStatus(node, true);
            return r;
        };
    }

    // Pointing at another server must not keep offering the old list.
    whenTyped(node, ["base_url", "api_key"], () => {
        refreshModels(node, { force: true });
        refreshStatus(node, true);
    });

    const presetBtn = dontSerialize(node.addWidget(
        "button", "📥 Load preset prompt", null, () => loadCard(node)));
    presetBtn._cocoGroup = "writing";
    foldAdvanced(node);

    const storyBtns = [
        dontSerialize(node.addWidget("button", "🆕 New story (empty the sheet)",
            null, () => setStorySheet(node, ""))),
        dontSerialize(node.addWidget("button", "↩ Undo the last sheet change",
            null, () => {
                if (node._prevSheet === undefined) {
                    toast("info", "Story sheet", "Nothing to undo yet.");
                    return;
                }
                setStorySheet(node, node._prevSheet);
            })),
    ];
    for (const b of storyBtns) b._cocoGroup = "memory";
    foldStory(node, storyBtns);
    buildSequence(node);

    // The card follows the target model - unless the box is empty, which
    // already means just that.
    const target = getWidget(node, "target_model");
    if (target) {
        const orig = target.callback;
        target.callback = function () {
            const r = orig?.apply(this, arguments);
            const card = String(getWidget(node, "system_prompt")?.value ?? "");
            if (card.trim() && !isWired(node, "system_prompt")) loadCard(node);
            return r;
        };
    }
    const card = getWidget(node, "system_prompt");
    if (card) {
        const hint = "Empty: the card of the target model is used.";
        card.options = card.options || {};
        card.options.placeholder = hint;
        const el = card.element || card.inputEl;
        if (el) el.placeholder = hint;
    }
    settleSoon(node);
}

function extendCoco(nodeType) {
    const proto = nodeType.prototype;

    const onNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
        const r = onNodeCreated?.apply(this, arguments);
        // The node built only to read the input order: never shown.
        if (!probing) buildNode(this);
        return r;
    };

    // Called with the saved node, before it is drawn. What depends on the wires
    // waits for settle().
    const onConfigure = proto.onConfigure;
    proto.onConfigure = function (saved) {
        const r = onConfigure?.apply(this, arguments);
        this._cocoLoaded = true;
        this._cocoSavedHeight = saved?.size?.[1];
        if (dropFalseHeights(this)) this._cocoStuck = true;
        settleSoon(this);
        return r;
    };

    // Connecting the last empty picture socket grows the next one;
    // unwiring the bottom ones takes the spares away again.
    const onConnectionsChange = proto.onConnectionsChange;
    proto.onConnectionsChange = function (type) {
        const r = onConnectionsChange?.apply(this, arguments);
        // While the graph is still being rebuilt the links are half restored,
        // so counting sockets then would trim the ones a wire is about to land
        // on. LiteGraph.INPUT === 1, LiteGraph.OUTPUT === 2.
        if (app.configuringGraph) return r;
        if (type === 1) setTimeout(() => syncPictureSlots(this), 0);
        if (type === 2) {
            setTimeout(() => {
                syncPromptOutputs(this);
                if (this._cocoApplySequence) resizeAround(this, this._cocoApplySequence);
            }, 0);
        }
        return r;
    };

    const onDrawForeground = proto.onDrawForeground;
    proto.onDrawForeground = function (ctx) {
        const r = onDrawForeground?.apply(this, arguments);
        if (this.flags?.collapsed) return r;
        // Runs before the widgets are drawn: a widget added or swapped
        // since (the model list, the preview box) is tinted in time.
        tintWidgets(this);
        const btn = this._cocoSeqBtn;
        if (btn && !btn.hidden) {       // a video may have been muted since
            const label = sequenceLabel(this);
            if (btn.label !== label) btn.label = label;
        }
        drawStatus(this, ctx);
        return r;
    };

    const onExecuted = proto.onExecuted;
    proto.onExecuted = function (message) {
        if (belongsElsewhere(resultOf(message))) return;
        onExecuted?.apply(this, arguments);
        if (message) showResult(this, message);
    };
}

// The two counters: the token count first, then the text it counted. Both boxes
// are rebuilt from the run's result, never from widgets_values.
function extendPreview(nodeType) {
    const proto = nodeType.prototype;

    const onNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
        const r = onNodeCreated?.apply(this, arguments);
        whenTyped(this, ["api_key"], () => storeKey(this));
        return r;
    };

    const onExecuted = proto.onExecuted;
    proto.onExecuted = function (message) {
        onExecuted?.apply(this, arguments);
        if (message?.info != null) {
            const info = asText(message.info);
            const w = showText(this, "token_count", info);
            // Over budget is the one thing worth spotting without reading.
            const el = w.element || w.inputEl;
            if (el) el.style.color = info.includes("OVER") ? "#ff6b6b" : "";
        }
        if (message?.text != null) showText(this, "preview_text", asText(message.text));
        redraw();
    };

    const onConfigure = proto.onConfigure;
    proto.onConfigure = function () {
        const r = onConfigure?.apply(this, arguments);
        dropFalseHeights(this);
        setTimeout(() => {
            makeAllResizable(this);
            storeKey(this);
        }, 250);
        return r;
    };
}

app.registerExtension({
    name: "comfy.LLMPromptStudio",
    settings: [{
        id: COLOURS_SETTING,
        category: ["coco (LLM Prompt Studio)", "Look", "Colour groups"],
        name: "Colour the settings by group",
        tooltip: "Off: the settings keep ComfyUI's own colours; only the red " +
            "LLM on/off switch stays.",
        type: "boolean",
        defaultValue: true,
        onChange: redraw,
    }],
    async setup() {
        startStatusPolling();
        followNodesMode();
        // A tab that is left keeps its nodes, and coming back to it does not
        // configure anything: the canvas is just shown another graph.
        app.canvas?.canvas?.addEventListener("litegraph:set-graph",
            () => setTimeout(showWaitingResults, 100));
        await loadTemplates();
    },
    async beforeConfigureGraph(graphData) {
        await loadTemplates();
        repairWorkflow(graphData);
    },
    async afterConfigureGraph() {
        // After settle(), so the boxes and the saved sheet are in place.
        setTimeout(showWaitingResults, 400);
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (PREVIEW_NODES.has(nodeData.name)) extendPreview(nodeType);
        else if (NODE_NAMES.has(nodeData.name)) extendCoco(nodeType);
    },
});
