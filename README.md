# Estrangement vectors

Steering a language model's hidden states towards literary estrangement: the familiar, seen as if for the first time. This is an independent adaptation of Vechtomova et al., [*Activation Steering for Creative Estrangement*](https://ovechtom.github.io/supplementary-material/) (ICCC 2026), and is not affiliated with the authors. It runs on a local GGUF model (made for Hermes 2 Pro, Llama 3 8B, as pulled with Ollama), and was made as a research companion to [Archive](https://seriv-canvas.vercel.app), a typewriter for seeing your own writing afresh.

A **steering vector** is a direction inside the model. The model reads pairs of passages about the same scene: one plain, one estranged. The vector is the average difference between the two, taken at one layer. While the model writes, the vector is added to that layer, so the writing leans towards estrangement. The prompt and the weights stay the same.

Ollama can't do this, because it doesn't give access to the hidden states. llama.cpp, which Ollama is built on, can. `steer.py` uses llama.cpp through `llama-cpp-python`, on the same `.gguf` file Ollama downloaded, so nothing new needs downloading.

## Where it stands

Nothing here is fine-tuned, and nothing will be: steering leaves the model's weights exactly as they are. It adds a direction to the model's hidden states while it writes, and stops when it stops. What there is so far:

- **Pairs:** 56 contrastive pairs, written by hand for this.
- **Code:** `steer.py` (llama.cpp) and `lens.py` (TransformerLens), both checked on a tiny random model.
  - The two read the same hidden states: their vectors agree at every layer (cosine 1.000), with the same table.
  - They steer the same way: greedy writing, unsteered, single-layer and dual-layer, comes out token for token the same from both.
- **Not done yet:** no vectors have been built from a real model, and nothing has been evaluated. Step 1 below makes the vectors, and *Analysing it as the paper did*, at the end, is the evaluation.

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

## Play with it in the terminal

Load the model once in Python, then write as often as you like, changing the vector, layer, strength and seed between tries:

```python
import types, numpy as np
import steer

m = steer.Model('hf.co/NousResearch/Hermes-2-Pro-Llama-3-8B-GGUF:Q5_K_M')    # or a .gguf path
ctx = m.context()
vecs = dict(np.load('vectors.npz'))
opts = types.SimpleNamespace(system=None, temp=0.9, top_p=0.9, max_tokens=400, decay=200)

story = 'Write a short story about someone waiting for public transit after work.'
print(steer.write_one(m, ctx, story, [], vecs, opts, seed=1))                                  # unsteered
print(steer.write_one(m, ctx, story, [('first', 13, 6.0)], vecs, opts, seed=1))                # one layer
print(steer.write_one(m, ctx, story, [('first', 13, 6.0), ('second', 14, 4.5)], vecs, opts, seed=1))   # two
print(steer.write_one(m, ctx, story, [('first', 13, -6.0)], vecs, opts, seed=1))               # away from it

# the vectors are plain arrays: how alike are two modes at layer 13?
print(float(vecs['first_wrongness'][13] @ vecs['first_memory'][13]))
```

The same seed with a different strength shows only what the steering changed. A negative strength steers away from estrangement: the paper found that this flattens the prose into something affectless, which is evidence that the direction means something.

## Look inside with TransformerLens

`lens.py` does the same steering in [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens), and adds what only full access to the model can show. Use TransformerLens 4 or later, which replaced `HookedTransformer` with `TransformerBridge`; most examples online still use the old API.

```bash
pip install transformer-lens gguf      # brings PyTorch and transformers
```

TransformerLens runs the full weights, not the quantised GGUF. Hermes 2 Pro in bfloat16 needs about 16 GB of memory, plus room to work. That means a Mac with 32 GB or more, or a GPU with 24 GB or more; 16 GB machines will swap and crawl. The weights come either from Hugging Face (the default, `NousResearch/Hermes-2-Pro-Llama-3-8B`, about 16 GB to download) or from your Ollama file, unpacked to full weights, so it's the same model `steer.py` steers:

```bash
python lens.py build --gguf hf.co/NousResearch/Hermes-2-Pro-Llama-3-8B-GGUF:Q5_K_M
```

| Command | What it shows |
|---|---|
| `build` | The vectors again, read from `blocks.N.hook_resid_post`, with the layer table. A last column gives the cosine with `steer.py`'s vectors, layer by layer. Expect close to 1 (the GGUF's quantisation costs a little). |
| `write --steer first:13:6 --steer second:14:4.5` | Steered writing through a hook on the residual stream: generated tokens only, cosine decay, as `steer.py`. |
| `words --vector first --layer 13` | The logit lens of a direction: the words it pushes up and down if read straight out at the last layer. This gives the flavour of a direction, not what the model will write. |
| `layers --vector first --layer 13` | For the pairs, how much each layer's attention and MLP add to the difference along the direction. The parts add up exactly to the whole, so you can see where in the model estrangement is built. |
| `surprisal runs/sweep-….md` | GPT-2's mean surprisal per token for each text in a sweep: the paper's measure of how unexpected the words are, taken from a model other than the one steered. |

In Python, `lens.load` gives you the `TransformerBridge` to explore yourself:

```python
import types, lens
bridge, tok = lens.load(types.SimpleNamespace(gguf='hf.co/NousResearch/Hermes-2-Pro-Llama-3-8B-GGUF:Q5_K_M',
                                              hf=lens.HF_MODEL, dtype='bfloat16', device=None))
logits, cache = bridge.run_with_cache(lens.tokens(bridge, tok, 'They said the cliff was not there.'))
cache['blocks.13.hook_resid_post'].shape        # [1, tokens, 4096]: the residual stream after layer 13
cache['blocks.13.attn.hook_pattern'].shape      # [1, heads, tokens, tokens]: where each head looks
```

## Analysing it as the paper did

| The paper | Here |
|---|---|
| Layer sweep: direction norm, relative L2, consistency, cross-file alignment | `steer.py build` (and `lens.py build`) |
| α sweeps, single-layer, and negative steering | `steer.py sweep --steer first:13 --alphas -8,-6,-4,-2,0,2,4,6,7.5,8` |
| Dual-layer composition | `steer.py sweep --steer first:13:6 --steer second:14 --alphas 2,3,4,4.5,5` |
| Explicit prompting for comparison (stream of consciousness, experimental, fragmented) | `steer.py write` with no `--steer` and a `--prompt` asking for that kind of writing |
| Token surprisal from GPT-2 (117M) | `lens.py surprisal` |
| Seven metrics (imagery, indeterminacy, originality, register, coherence, estrangement, syntactic estrangement), scored 1–5 by an LLM judge that writes one sentence of reasoning first, five times at temperature 0.7, averaged, then checked with a second judge | Not here yet |
| 15 prompts in three tiers of closeness to the literary pairs (sentence embeddings) | Not here yet: use several `--prompt`s |
| A blind analysis of the judge's reasons, and readers rating strangeness and coherence | People: you and your readers |

The paper's central picture is coherence against estrangement, one point per condition (their Figure 2). It needs the seven-metric judge. Use a judge stronger than the model steered: the paper found smaller judges can't tell register from real strangeness.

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

- The code (`steer.py`, `lens.py`, `tests/`) is under the [MIT licence](LICENSE).
- The pairs (`pairs.jsonl`) are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): you may reuse and adapt them if you credit this repository.
- Models keep their own licences: Hermes 2 Pro follows the Llama 3 licence. Neither a model nor vectors built from one are included here.
