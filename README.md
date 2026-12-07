# Estrangement vectors

Steering a language model's hidden states towards literary estrangement: the familiar, seen as if for the first time. This is an independent adaptation of Vechtomova et al., [*Activation Steering for Creative Estrangement*](https://ovechtom.github.io/supplementary-material/) (ICCC 2026), and is not affiliated with the authors. It runs on a local GGUF model (made for Hermes 2 Pro, Llama 3 8B, as pulled with Ollama), and was made as a research companion to [Archive](https://seriv-canvas.vercel.app), a typewriter for seeing your own writing afresh.

A **steering vector** is a direction inside the model. The model reads pairs of passages about the same scene: one plain, one estranged. The vector is the average difference between the two, taken at one layer. While the model writes, the vector is added to that layer, so the writing leans towards estrangement. The prompt and the weights stay the same.

Ollama can't do this, because it doesn't give access to the hidden states. llama.cpp, which Ollama is built on, can. `steer.py` uses llama.cpp through `llama-cpp-python`, on the same `.gguf` file Ollama downloaded, so nothing new needs downloading.

## Setup

You need about 6 GB of free memory for the model. If Ollama still has it loaded, free that first with `ollama stop hf.co/NousResearch/Hermes-2-Pro-Llama-3-8B-GGUF:Q5_K_M`.

```bash
git clone https://github.com/nooruddinbakhtiyar/estrangement-vectors.git
cd estrangement-vectors
python3 -m venv .venv && source .venv/bin/activate
pip install numpy llama-cpp-python
```

- **Mac (Apple Silicon):** this builds with Metal, the GPU. If it fails, use the prebuilt Metal version: `pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/metal`.
- **NVIDIA GPU:** `CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python`.
- **Windows without build tools:** the prebuilt CPU version, `--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`.

`--model` takes either the Ollama name (the default is the Hermes 2 Pro name above) or the path of a `.gguf` file. With a name, the script finds the file with `ollama show --modelfile`.

## 1. Build the vectors (a minute or two)

```bash
python steer.py build
```

The model reads the 56 pairs in `pairs.jsonl`. For every passage it records each layer's output, averaged over the last 32 tokens. Then it saves the directions to `vectors.npz`, each scaled to length 1:

| Vector | Made from |
|---|---|
| `first` | all 40 first-order pairs: plain prose against estranged prose |
| `first_attention`, `first_identity`, `first_surroundings`, `first_memory`, `first_wrongness` | each mode on its own |
| `second` | all 16 second-order pairs: both sides are already literary, and only one has something impossible in it |
| `second_wrongness`, `second_memory` | each second-order mode on its own |

It also prints a table, one row per layer:
- **consist:** how much the pairs agree, as the average cosine between their differences.
- **align:** how much the modes point the same way.
- **hidden:** how long the hidden state is at that layer, which tells you how big a strength α is in proportion.

In the paper, consist and align both peaked at layer 13 of 32, about 40% deep, for Llama 3.1 8B. Hermes 2 Pro is a Llama 3 8B, so expect the peak near there. The script names the layer where the two peak.

## 2. Find the zone (single layer)

```bash
python steer.py sweep --steer first:13 --alphas 0,2,4,6,7.5,8
```

This writes the same story at each strength, from the same seed, into `runs/sweep-….md`. (`runs/` is kept out of git, since a sweep on your own note holds that note. To share one, read it first, then `git add -f` it.) By default the story is the paper's prompt: someone waiting for public transit after work. The paper found two regimes:

- **Moderate α:** richer, more literary prose (*"The coat hung in the closet like a ghost of another era"*), but no estrangement.
- **High α:** estrangement arrives suddenly, together with collapse: repetition, loops (*"The sound of the sound of the sound"*).

On Llama 3.1 the step came between 7.5 and 8. On Mistral 7B it came lower, at 4 to 6. Your model will have its own threshold: note the last α before the collapse.

## 3. Coherent estrangement (two layers)

Single-layer steering never got both strangeness and sense together. Adding a second-order vector at the next layer did:

```bash
python steer.py sweep --steer first:13:6 --steer second:14 --alphas 2,3,4,4.5,5
```

The first vector stays at its strength, and the second one is swept. Use your own α from step 2 in place of 6. You can also try `second_wrongness:14` or `second_memory:14`.

In the paper's zone (around 3.0 to 4.5 here), sentences stay whole and plain, but what they say cannot quite be so:
> The bus that had been late, was late. The bus that had been on time, was not. The bus that was coming, was not.

Look for these signs in the text:
- **Time contradicting itself:** the bus is late and early at once.
- **The person shifting:** "A single figure sat in the chair. I sit here."
- **Absence turning to presence:** someone who was not there now is.

Above that zone it collapses again.

## 4. On your own notes

```bash
python steer.py write --steer first:13:6 --steer second:14:4.5 --note my-note.txt
```

`--note` asks the model to write about the same things as your note, in the first person. `--prompt "…"` asks anything else. `--seed` changes the draw. Other options are `--temp`, `--top-p`, `--max-tokens` and `--decay`; see `python steer.py write -h`.

## How faithful it is to the paper

**The same as the paper:**
- the vector is the mean difference over the last 32 tokens of each passage, made unit length;
- it is added to the output of the block, with layers counted from 0 as in Hugging Face's `model.layers[13]`;
- it is added only to the tokens the model writes, never to the prompt;
- its strength falls from α to 0 over the first 200 tokens, on a cosine;
- sampling uses temperature 0.9, top-p 0.9, at most 400 tokens and a fixed seed;
- dual-layer steering puts the two vectors at two adjacent layers.

**Different from the paper:**
- **The pairs are new.** They're written for the kinds of notes kept in Archive (kettles, buses, critiques, lists, laundry). Each of the paper's five modes is placed in everyday scenes:
  - *attention* for the Contemplative mode;
  - *wrongness* for the Lynchian mode;
  - *identity* for *Lost Highway*;
  - *surroundings* for *Stalker*;
  - *memory* for *Solaris*.
- **Fewer pairs:** 8 per mode instead of 12.
- **The second-order pairs** are *wrongness* and *memory*, matching the paper's Lynchian and Solaris pairs.
- **A different model:** a Q5_K_M quantised Hermes 2 Pro instead of full-precision Llama 3.1 8B Instruct.

The paper's own pairs are on its supplementary site. To use them, put them in `pairs.jsonl` in the same format, one per line: `{"set": "…", "order": 1 or 2, "plain": "…", "strange": "…"}`. For order 2, `plain` is the same literary passage with nothing impossible in it. Keep each pair's two sides within about 15% of each other in length.

**Checked:** `tests/` checks the mechanics on a tiny random Llama 3 model, with no download:
- the hidden states read reproduce llama.cpp's own logits;
- the vector lands at exactly the layer named, and the layers below it are untouched;
- each token gets α·s(t), the strength from the cosine schedule;
- the prompt is read unsteered, and α 0 gives the same text as no steering.

```bash
pip install gguf
python tests/make_tiny.py path/to/ggml-vocab-llama-bpe.gguf tests/tiny.gguf
python tests/check.py tests/tiny.gguf
```

`ggml-vocab-llama-bpe.gguf` is the Llama 3 tokenizer without weights. You can get it from llama.cpp's `models/` folder, or from the llama-cpp-python source package under `vendor/llama.cpp/models/`.

Whether a real model estranges well is for the runs to show.

## Into Archive

Archive's own AI runs on a hosted service that only returns text, so it can't steer. A steered model would have to be served from your own machine and Archive pointed at it. Archive asks for JSON, and strong steering can break JSON, so the steering would best go on the text Archive types out at the end, which it can also read as plain text.

## Cite

The method is from:

> Olga Vechtomova, Greg French, Xavier Schneider, Olivier Poulin and Jeff Bos. 2026. Activation Steering for Creative Estrangement: Generating Evocative Narrative Through Controlled Disruption of Language Models. In *Proceedings of the 17th International Conference on Computational Creativity (ICCC 2026)*.

Their supplementary material, with their own pairs and generated stories, is at https://ovechtom.github.io/supplementary-material/.

## Licence

- The code (`steer.py`, `tests/`) is under the [MIT licence](LICENSE).
- The pairs (`pairs.jsonl`) are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): you may reuse and adapt them if you credit this repository.
- Models keep their own licences: Hermes 2 Pro follows the Llama 3 licence. Neither a model nor vectors built from one are included here.
