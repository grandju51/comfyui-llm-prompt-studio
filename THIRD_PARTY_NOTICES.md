# Texts from other projects

The [MIT licence](LICENSE) of this repository covers its code and the texts
written for it. It does **not** cover the texts below: they come from other
projects, in whole or in part, and stay under their own licences.

**Read these licences before you use the cards concerned.** Two of them are
narrow:

- **MiniMax H3** and **MiniMax H3 Image**: their licences leave out the European
  Union, the United Kingdom, South Korea and the United States.
- **Qwen-Image 2.1**: non-commercial use only.

They are about these texts. The licence of each image, video or music model is a
separate matter: see its own page.

## Prompt cards ([prompt_templates.py](prompt_templates.py))

| Card | Comes from | Licence | What was changed |
|---|---|---|---|
| Ideogram 4 - JSON caption, JSON layout | [`magic_prompt_system_prompts/v1.txt`](https://github.com/ideogram-oss/ideogram4/blob/main/src/ideogram4/magic_prompt_system_prompts/v1.txt), Ideogram | [Apache 2.0](licenses/Apache-2.0.txt) | Word for word, plus a last section on how the idea reaches the LLM. The *layout* card also has a section on style and one on placing elements, and the sentences that kept style out of the JSON are replaced |
| MiniMax H3 Image (text to image), - edit | [`prompt/t2i/task_prompt.txt` and `prompt/edit/task_prompt.txt`](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE), MiniMax | [MiniMax-H3-Image Community License](licenses/MiniMax-H3-Image-Community-License.txt) | Word for word, except the answer: the prompt alone instead of a JSON object with an aspect ratio |
| MiniMax H3 - the seven video cards | [the two prompt-writing guides](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/docs), MiniMax | [MiniMax H3 Community License](licenses/MiniMax-H3-Community-License.txt) | Rewritten as instructions for an LLM. Up to a fifth of a card is in the guides' own words, their examples above all |
| Qwen-Image 2.1 (text to image), - edit | [`prompt_rewrite/prompts`](https://github.com/QwenLM/Qwen-Image-2.1/tree/main/prompt_rewrite/prompts), Qwen | [Qwen Research License](licenses/Qwen-Research-License.txt) | Rewritten and shortened. About 20 % of the first card and 15 % of the second are in Qwen's own words. Always in English, no JSON around the answer |
| MOSS-Image (text to image) | [the prompt-enhancer skill](https://github.com/OpenMOSS/MOSS-Image/blob/main/skills/moss-image-prompt-enhancer/SKILL.md), OpenMOSS | [Apache 2.0](licenses/Apache-2.0.txt) | Rewritten; one sentence is kept |
| YuE2 (music style) | [`examples/tonight-awake.json`](https://huggingface.co/m-a-p/YuE2-3B/blob/main/examples/tonight-awake.json), M-A-P | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | One line of tags, quoted as an example |

The other cards were written for this project, from the public guides listed in
the [README](README.md#how-prompts-were-tuned-sources).

## Elsewhere

| What | Comes from | Licence |
|---|---|---|
| The thinking instructions added for Magistral and Ministral 3 Reasoning ([thinking.py](thinking.py)) | [Mistral's system prompt](https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512), Mistral AI, without its sentence on Markdown and LaTeX | [Apache 2.0](licenses/Apache-2.0.txt) |
| The Wan 2.2 negative prompt ([tags.py](tags.py)) | [Wan 2.2's configuration](https://github.com/Wan-Video/Wan2.2), Wan team | [Apache 2.0](licenses/Apache-2.0.txt) |
| The Anima and Illustrious negative tags ([tags.py](tags.py)) | the model cards of [Anima](https://huggingface.co/circlestone-labs/Anima) and [Illustrious](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0) | those of the models |
