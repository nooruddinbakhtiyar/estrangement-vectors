# Estrangement vectors

Make a language model write so that ordinary things read as strange, by nudging it from the inside. The model isn't retrained and the prompt isn't changed: a direction is added to the model's hidden states while it writes.

```
The clock in our kitchen is a plain white one above the door. Last week I changed its battery, and now it
keeps good time. In the evenings it is exactly right, and in the mornings it is right again, though in
between there are hours it does not count.
```

The above writing is estranged as per the criteria that Viktor Schklovsky set, where the text is in an impeded form, estranged so to speak, affecting one's perception as they read as compared to everyday speech.

## How it works

1. **Pairs.** `pairs.jsonl` holds 56 pairs of short passages. Both passages in a pair describe the same everyday scene: one plainly, one strangely.
2. **A direction.** The model reads every passage. At each layer, the difference between how it holds the strange passage and the plain one is averaged over all the pairs. That average is a direction, the *steering vector*.
3. **Steering.** While the model writes, the vector is added at one layer. Its strength is **α** (alpha). It is strongest on the first word written and fades to nothing over the first 200 tokens, which keeps the text from getting stuck in loops.

Take the vector away and the model is exactly as it was, at **α** 0

The pairs come in two kinds, and each kind makes its own vector:

- **first:** plain against strange (40 pairs, in five moods: *attention*, *identity*, *surroundings*, *memory*, *wrongness*).
- **second:** both passages already literary, and only one has something impossible in it (16 pairs, in two moods: *wrongness* and *memory*).

Each mood also gets a vector of its own, such as `first_memory` or `second_wrongness`.

## What you need

- A GGUF model of the Llama family. This was made with Hermes 2 Pro (Llama 3 8B, Q5_K_M), as pulled with Ollama. It needs about 6 GB of memory.
- Python 3.10 or later.

```bash
git clone https://github.com/nooruddinbakhtiyar/estrangement-vectors.git
cd estrangement-vectors
python3 -m venv .venv && source .venv/bin/activate
pip install numpy llama-cpp-python
```

- **Mac (Apple Silicon):** this uses the GPU (Metal). If the install fails, try the prebuilt version: `pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/metal`.
- **NVIDIA GPU:** `CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python`.
- **Windows without build tools:** add `--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`.

`--model` takes a `.gguf` path or an Ollama model name; the default is `hf.co/NousResearch/Hermes-2-Pro-Llama-3-8B-GGUF:Q5_K_M`. Ollama itself can't steer, because it gives no access to the hidden states, but its model file works here. If Ollama has the model loaded, free the memory first with `ollama stop <model>`.

## Quick start

**1. Build the vectors** (a minute or two):

```bash
python steer.py build
```

This saves `vectors.npz` and prints a table with one row per layer. **consist** is how much the pairs agree on the direction, and **align** is how much the moods point the same way. The script names the layer where both are highest: for 8B Llama models, expect one about 40% of the way in, around layer 13 of 32.

**2. Find the strength:**

```bash
python steer.py sweep --steer first:13 --alphas 0,2,4,6,7.5,8
```

This writes the same story at each strength, from the same starting point, into one file in `runs/`. Read it from top to bottom:
- **At low α** the prose gets richer, but no stranger.
- **Above some point** it turns strange, and soon after it breaks down: repeated words, loops.

Note the last α before the breakdown.

**3. Add a second layer.** Strangeness and sense together come more easily from two vectors at neighbouring layers. Hold the first a little below where it broke (on Hermes 2 Pro it broke near α 5, so 3.5) and sweep the second:

```bash
python steer.py sweep --steer first:13:3.5 --steer second:14 --alphas 1,1.5,2,2.5,3
```

Look for sentences that stay whole and plain while what they say can't be so: a time that's early and late at once, a *she* that becomes an *I*, someone absent who is suddenly there.

**4. Write:**

```bash
python steer.py write --steer first:13:3.5 --steer second:14:2 --prompt "Write about a morning in the kitchen."
python steer.py write --steer first:13:3.5 --steer second:14:2 --note my-text.txt
```

`--note` asks the model to write about the same things as a text file of yours. You can also set `--seed`, `--temp`, `--top-p`, `--max-tokens` and `--decay`; see `python steer.py write -h`. A negative α steers away from strangeness, towards flat, plain prose.

`runs/` is kept out of git, because a sweep on your own text contains that text.

## In Python

Load the model once, then try as many settings as you like:

```python
import types, numpy as np
import steer

m = steer.Model('hf.co/NousResearch/Hermes-2-Pro-Llama-3-8B-GGUF:Q5_K_M')
ctx = m.context()
vecs = dict(np.load('vectors.npz'))
opts = types.SimpleNamespace(system=None, temp=0.9, top_p=0.9, max_tokens=400, decay=200)

prompt = 'Write a short story about someone waiting for a bus.'
print(steer.write_one(m, ctx, prompt, [], vecs, opts, seed=1))                         # not steered
print(steer.write_one(m, ctx, prompt, [('first', 13, 6.0)], vecs, opts, seed=1))       # one layer
print(steer.write_one(m, ctx, prompt, [('first', 13, 6.0), ('second', 14, 4.5)], vecs, opts, seed=1))

print(float(vecs['first_wrongness'][13] @ vecs['first_memory'][13]))   # how alike two moods are, at layer 13
```

With the same seed, the only difference between two texts is the steering.

## Looking inside, with TransformerLens

`lens.py` does the same steering in [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) 4 (which uses `TransformerBridge`; older tutorials use `HookedTransformer`, which was removed). It runs the full weights, so it needs much more memory than `steer.py`: about 16 GB for an 8B model, so a 32 GB Mac or a 24 GB GPU.

```bash
pip install transformer-lens gguf
python lens.py build --gguf hf.co/NousResearch/Hermes-2-Pro-Llama-3-8B-GGUF:Q5_K_M
```

| Command | What it does |
|---|---|
| `build` | Builds the vectors again and compares them with `steer.py`'s, layer by layer. They should agree closely. |
| `write --steer first:13:3.5` | Steered writing, as with `steer.py`. |
| `words --vector first --layer 13` | The words a vector pushes up and down (a "logit lens"). This gives its flavour, not what the model will write. |
| `layers --vector first --layer 13` | How much each layer's attention and MLP add to the direction. |
| `surprisal runs/sweep-….md` | How unexpected each text in a sweep is, measured by GPT-2, a different model from the one steered. |

Without `--gguf`, the model is downloaded from Hugging Face (`NousResearch/Hermes-2-Pro-Llama-3-8B`, about 16 GB). In Python, `lens.load` gives you the model to explore:

```python
import types, lens
bridge, tok = lens.load(types.SimpleNamespace(gguf='hf.co/NousResearch/Hermes-2-Pro-Llama-3-8B-GGUF:Q5_K_M',
                                              hf=lens.HF_MODEL, dtype='bfloat16', device=None))
logits, cache = bridge.run_with_cache(lens.tokens(bridge, tok, 'The bus was early and late.'))
cache['blocks.13.hook_resid_post']        # the hidden state after layer 13
cache['blocks.13.attn.hook_pattern']      # where each attention head looks
```

## Judging the results

So far you can measure:
- **The layer table** from `build`.
- **Sweeps** over strength, one layer or two, and negative α.
- **Surprisal**, from `lens.py`.
- **A baseline:** `write` with no `--steer`, and a prompt that simply asks for strange writing.

Not here yet: a second, stronger model that reads each text and scores how strange and how coherent it is. Plotting coherence against strangeness for each setting is the clearest way to find the sweet spot. Until then, read the sweeps yourself, or ask other people which texts feel strange and still make sense.

## Files

| File | |
|---|---|
| `steer.py` | Build, sweep and write, with llama.cpp. |
| `lens.py` | The same in TransformerLens, plus tools to look inside. |
| `pairs.jsonl` | The pairs, one per line: `{"set": "memory", "order": 1, "plain": "…", "strange": "…"}`. Add your own; keep each pair's two passages close in length. |
| `tests/` | Checks on a tiny random model (see below). |

## Checks

`tests/` builds a tiny random Llama 3 model, so the code can be checked without downloading anything. It checks that:
- the hidden states read are the real ones;
- the vector lands at exactly the layer named;
- the strength fades as it should;
- the prompt is never steered.

`steer.py` and `lens.py` were also checked against each other on it: they build the same vectors at every layer and write the same text.

```bash
pip install gguf
python tests/make_tiny.py path/to/ggml-vocab-llama-bpe.gguf tests/tiny.gguf
python tests/check.py tests/tiny.gguf
```

`ggml-vocab-llama-bpe.gguf` (the Llama 3 tokenizer, without weights) is in llama.cpp's `models/` folder.

No vectors are included: build them from the pairs with your own model. The strengths above (layer 13 at α 3.5, layer 14 at α 2) worked best on Hermes 2 Pro (Q5_K_M); another model will need its own sweeps.

## Credits

The method follows the paper:

Vechtomova, O., French, G., Schneider, X., Poulin, O., & Bos, J. (2026). Activation steering for creative estrangement: Generating evocative narrative through controlled disruption of language models. https://ov-research.uwaterloo.ca/pdf/activation-steering-paper.pdf

Their material is at https://ovechtom.github.io/supplementary-material/. This is an independent version, not affiliated with the authors, with its own pairs.

## AI Acknowledgment

Claude Opus 5.5 was used for the repository structure, README.md, pairs.jsonl and finally for the comments in all the other files. 

## Licence

- **Code** (`steer.py`, `lens.py`, `tests/`): [MIT](LICENSE).
- **Pairs** (`pairs.jsonl`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reuse them freely, with credit.
- **Models:** each keeps its own licence (Hermes 2 Pro follows the Llama 3 licence). No model, and no vectors built from one, are included.
