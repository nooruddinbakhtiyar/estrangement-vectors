#!/usr/bin/env python3
"""Look inside the model with TransformerLens: the steering of steer.py, and what TransformerLens can show besides.

TransformerLens runs the model's full weights in PyTorch, not the GGUF that llama.cpp runs. It needs more memory (an
8B model in bfloat16 is about 16 GB), but it sees everything: every layer, every attention head, the unembedding.

  python lens.py build      the vectors again from pairs.jsonl (blocks.N.hook_resid_post, the last 32 tokens), with
                            the layer table, and how closely they match steer.py's vectors.npz
  python lens.py write      steered writing, through a hook on the residual stream (generated tokens only, cosine decay)
  python lens.py words      the logit lens of a vector: which words its direction pushes up, and which down
  python lens.py layers     which layers' attention and MLP write the direction, over the pairs
  python lens.py surprisal  GPT-2's surprisal of each text in a sweep file (the paper's model-independent measure)

The model comes from Hugging Face (--hf, by default NousResearch/Hermes-2-Pro-Llama-3-8B, about 16 GB to download) or
from a GGUF file (--gguf: a path, or an Ollama model name), read back into full weights by transformers, so that it is
the very model steer.py steers.
"""
import argparse, json, math, os, re, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
POOL, DECAY = 32, 200
HF_MODEL = 'NousResearch/Hermes-2-Pro-Llama-3-8B'
RESID = 'blocks.{}.hook_resid_post'


# ---------- the model ----------

def device_of(name):
    import torch
    if name:
        return name
    if torch.cuda.is_available():
        return 'cuda'
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def gguf_path(name):
    if os.path.isfile(name):
        return name
    try:
        out = subprocess.run(['ollama', 'show', '--modelfile', name], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        out = ''
    for line in out.splitlines():
        m = re.match(r'FROM\s+(\S.*)$', line.strip())
        if m and os.path.isfile(m.group(1).strip()):
            return m.group(1).strip()
    sys.exit(f'Could not find the GGUF file for "{name}"')


def load(a):
    """A TransformerBridge (TransformerLens 4) around the model, and its tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformer_lens.model_bridge import TransformerBridge
    dtype = getattr(torch, a.dtype)
    dev = device_of(a.device)
    t0 = time.time()
    if a.gguf:
        path = gguf_path(a.gguf)
        folder, name = os.path.split(os.path.abspath(path))
        tok = AutoTokenizer.from_pretrained(folder, gguf_file=name)
        hf = AutoModelForCausalLM.from_pretrained(folder, gguf_file=name, dtype=dtype)
        label = os.path.basename(path)
    else:
        tok = AutoTokenizer.from_pretrained(a.hf)
        hf = AutoModelForCausalLM.from_pretrained(a.hf, dtype=dtype)
        label = a.hf
    bridge = TransformerBridge.boot_transformers(a.hf, hf_model=hf, tokenizer=tok, device=dev, dtype=dtype)
    bridge.eval()
    print(f'{label}: {bridge.cfg.n_layers} layers of {bridge.cfg.d_model}, on {dev} in {a.dtype} '
          f'({time.time() - t0:.0f} s)', flush=True)
    return bridge, tok


def tokens(bridge, tok, text):
    """A passage as the model reads it: BOS, then the text."""
    import torch
    ids = tok(text, add_special_tokens=False)['input_ids']
    if tok.bos_token_id is not None:
        ids = [tok.bos_token_id] + ids
    return torch.tensor([ids], device=bridge.cfg.device)


def chat_tokens(bridge, tok, prompt, system=None):
    import torch
    msgs = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': prompt}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    ids = tok(text, add_special_tokens=False)['input_ids']
    if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
        ids = [tok.bos_token_id] + ids
    return torch.tensor([ids], device=bridge.cfg.device)


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1, n)


def mean_cos(rows):
    u = unit(rows)
    k = u.shape[0]
    if k < 2:
        return np.full(u.shape[1], np.nan)
    s = np.einsum('ild,jld->lij', u, u)
    return (s.sum((1, 2)) - k) / (k * (k - 1))


def pairs_of(path):
    return [json.loads(x) for x in open(path, encoding='utf-8') if x.strip()]


# ---------- build ----------

def pooled(bridge, tok, text, names):
    """The hooks named, each averaged over the passage's last POOL tokens: {name: [d_model]}."""
    import torch
    with torch.no_grad():
        _, cache = bridge.run_with_cache(tokens(bridge, tok, text), names_filter=lambda n: n in names)
    return {n: cache[n][0, -POOL:].float().mean(0).cpu().numpy() for n in names}


def build(a):
    bridge, tok = load(a)
    L = bridge.cfg.n_layers
    names = [RESID.format(i) for i in range(L)]
    pairs = pairs_of(a.pairs)
    diffs, norms, t0 = [], [], time.time()
    for i, p in enumerate(pairs):
        hp, hs = pooled(bridge, tok, p['plain'], names), pooled(bridge, tok, p['strange'], names)
        hp, hs = np.stack([hp[n] for n in names]), np.stack([hs[n] for n in names])
        diffs.append(hs - hp)
        norms += [np.linalg.norm(hp, axis=-1), np.linalg.norm(hs, axis=-1)]
        if (i + 1) % 8 == 0 or i + 1 == len(pairs):
            print(f'  {i + 1}/{len(pairs)}  ({time.time() - t0:.0f} s)', flush=True)
    D, hnorm = np.stack(diffs), np.mean(norms, 0)
    out = {'hidden_norm': hnorm.astype(np.float32)}
    print('\nlayer  hidden', end='')
    table = {}
    for order, name in ((1, 'first'), (2, 'second')):
        idx = [i for i, p in enumerate(pairs) if p.get('order', 1) == order]
        if not idx:
            continue
        sets = sorted({pairs[i]['set'] for i in idx})
        out[name] = unit(D[idx].mean(0)).astype(np.float32)
        means = []
        for s in sets:
            js = [i for i in idx if pairs[i]['set'] == s]
            means.append(D[js].mean(0))
            out[f'{name}_{s}'] = unit(means[-1]).astype(np.float32)
        table[name] = (np.linalg.norm(D[idx].mean(0), axis=-1),
                       np.nanmean([mean_cos(D[[i for i in idx if pairs[i]['set'] == s]]) for s in sets], 0),
                       mean_cos(np.stack(means)))
        print(f'   {name}: norm  consist  align', end='')
    other = dict(np.load(a.compare)) if a.compare and os.path.isfile(a.compare) else None
    if other:
        print('   cos with ' + os.path.basename(a.compare), end='')
    print()
    for il in range(L):
        row = ''.join(f'   {" " * len(n)}  {t[0][il]:5.2f}  {t[1][il]:6.3f} {t[2][il]:6.3f}' for n, t in table.items())
        if other and 'first' in other and other['first'].shape == out['first'].shape:
            row += f'   {float(out["first"][il] @ other["first"][il]):.3f}'
        print(f'{il:5}  {hnorm[il]:6.1f}{row}')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **out)
    print(f'\nSaved {a.out}. (The last column, when there, is the cosine between this "first" vector and steer.py\'s, '
          f'layer by layer: near 1 means the two ways of reading the model agree.)')


# ---------- write ----------

def steer_hooks(steer, vecs, decay, device, dtype):
    """Hooks that add alpha * s(t) * d to the residual stream after the layer named, for generated tokens only."""
    import torch
    hooks, state = [], {'t': 0}
    dirs = {}
    for name, layer, alpha in steer:
        v = torch.tensor(vecs[name][layer] * alpha, device=device, dtype=dtype)
        dirs[layer] = dirs[layer] + v if layer in dirs else v
    last = max(dirs) if dirs else None

    def make(layer):
        def hook(resid, hook):
            if resid.shape[1] != 1:                  # the prompt (read in one pass): unsteered
                return resid
            t = state['t']
            s = 0.5 * (1 + math.cos(math.pi * t / decay)) if t < decay else 0.0
            if layer == last:
                state['t'] += 1                       # (one step per token, counted once)
            return resid + s * dirs[layer]
        return hook
    for layer in dirs:
        hooks.append((RESID.format(layer), make(layer)))
    return hooks


def generate(bridge, tok, prompt, steer, vecs, a, seed):
    import torch
    torch.manual_seed(seed)
    ids = chat_tokens(bridge, tok, prompt, a.system)
    hooks = steer_hooks(steer, vecs, a.decay, bridge.cfg.device, next(bridge.parameters()).dtype)
    kw = dict(max_new_tokens=a.max_tokens, use_past_kv_cache=True, stop_at_eos=True, verbose=False, return_type='tokens')
    kw.update(dict(do_sample=True, temperature=a.temp, top_p=a.top_p) if a.temp > 0 else dict(do_sample=False))
    with torch.no_grad(), bridge.hooks(fwd_hooks=hooks):
        out = bridge.generate(ids, **kw)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def parse_steer(spec, vecs):
    parts = spec.split(':')
    if len(parts) != 3 or parts[0] not in vecs:
        sys.exit(f'--steer {spec}: give NAME:LAYER:ALPHA, NAME one of {", ".join(k for k in vecs if k != "hidden_norm")}')
    return parts[0], int(parts[1]), float(parts[2])


def write(a):
    vecs = dict(np.load(a.vectors))
    steer = [parse_steer(s, vecs) for s in a.steer]
    bridge, tok = load(a)
    prompt = a.prompt or 'Write a short story about someone waiting for public transit after work.'
    label = ' + '.join(f'{n} at layer {il}, α {al:g}' for n, il, al in steer) or 'unsteered'
    print(f'[{label}; temperature {a.temp}, top-p {a.top_p}, seed {a.seed}]\n')
    print(generate(bridge, tok, prompt, steer, vecs, a, a.seed))


# ---------- words: the logit lens of a direction ----------

def final_norm_weight(bridge):
    """The final RMSNorm's scale, which a direction passes through before the unembedding."""
    for name, p in bridge.named_parameters():
        if re.search(r'(^|\.)(ln_final|norm)(\._?original_component)?\.weight$', name) and p.ndim == 1:
            return p.detach().float()
    return None


def words(a):
    import torch
    vecs = dict(np.load(a.vectors))
    bridge, tok = load(a)
    d = torch.tensor(vecs[a.vector][a.layer], device=bridge.cfg.device).float()
    w = final_norm_weight(bridge)
    x = d * w if w is not None else d
    logits = x @ bridge.W_U.float()
    for title, idx in (('pushed up', torch.topk(logits, a.k).indices), ('pushed down', torch.topk(-logits, a.k).indices)):
        print(f'{a.vector} at layer {a.layer}, {title}: ' + ', '.join(repr(tok.decode([int(i)])) for i in idx))
    print('\n(The logit lens reads a direction as if it were already at the last layer: in the middle of the model it '
          'shows the flavour of a direction, not what the model will write.)')


# ---------- layers: who writes the direction ----------

def layers(a):
    """For the pairs, the difference (strange minus plain) that each layer's attention and MLP add to the residual
    stream, projected on the vector at --layer. They add up, with the embedding, to the residual stream's own
    difference there, so this shows which layers build the direction."""
    vecs = dict(np.load(a.vectors))
    bridge, tok = load(a)
    d = vecs[a.vector][a.layer]
    names = [f'blocks.{i}.{h}' for i in range(a.layer + 1) for h in ('hook_attn_out', 'hook_mlp_out')]
    names += [RESID.format(a.layer), 'blocks.0.hook_resid_pre']
    pairs = [p for p in pairs_of(a.pairs) if p.get('order', 1) == (2 if a.vector.startswith('second') else 1)]
    total = {n: 0.0 for n in names}
    for p in pairs:
        hp, hs = pooled(bridge, tok, p['plain'], names), pooled(bridge, tok, p['strange'], names)
        for n in names:
            total[n] += float((hs[n] - hp[n]) @ d) / len(pairs)
    whole, parts = total[RESID.format(a.layer)], total['blocks.0.hook_resid_pre']
    print(f'{a.vector}, along its direction at layer {a.layer}, averaged over {len(pairs)} pairs:\n')
    print(f'  embedding      {total["blocks.0.hook_resid_pre"]:8.3f}')
    for i in range(a.layer + 1):
        at, ml = total[f'blocks.{i}.hook_attn_out'], total[f'blocks.{i}.hook_mlp_out']
        parts += at + ml
        print(f'  layer {i:2}  attention {at:8.3f}   MLP {ml:8.3f}   ' + '█' * int(round(abs(at + ml) / max(abs(whole), 1e-9) * 40)))
    print(f'\n  all of them    {parts:8.3f}\n  the residual   {whole:8.3f}   (the two agree when every part is counted)')


# ---------- surprisal (GPT-2, as in the paper) ----------

def sections(path):
    """The texts of a sweep file from steer.py: {heading: text}."""
    out, head = {}, None
    for line in open(path, encoding='utf-8').read().split('\n'):
        if line.startswith('## '):
            head = line[3:].strip()
            out[head] = []
        elif head:
            out[head].append(line)
    return {h: '\n'.join(v).strip() for h, v in out.items() if '\n'.join(v).strip()}


def surprisal(a):
    import torch
    from transformer_lens.model_bridge import TransformerBridge
    gpt2 = TransformerBridge.boot_transformers(a.surprisal_model, device=device_of(a.device))
    gpt2.eval()
    print(f'Mean surprisal per token under {a.surprisal_model}, in bits (higher: less expected):\n')
    for head, text in sections(a.file).items():
        ids = gpt2.to_tokens(text)[:, :1024]
        with torch.no_grad():
            lp = torch.log_softmax(gpt2(ids).float(), -1)
        s = -lp[0, :-1].gather(-1, ids[0, 1:, None]).squeeze(-1) / math.log(2)
        print(f'  {float(s.mean()):5.2f}  {head}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--hf', default=HF_MODEL, help='a Hugging Face model id (default: %(default)s)')
    common.add_argument('--gguf', help='load from this GGUF file (or Ollama model name) instead')
    common.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float16', 'float32'])
    common.add_argument('--device', help='cuda, mps or cpu (default: the fastest there is)')
    common.add_argument('--vectors', default=os.path.join(HERE, 'vectors.npz'))
    common.add_argument('--pairs', default=os.path.join(HERE, 'pairs.jsonl'))
    b = sub.add_parser('build', parents=[common])
    b.add_argument('--out', default=os.path.join(HERE, 'vectors-tl.npz'))
    b.add_argument('--compare', default=os.path.join(HERE, 'vectors.npz'), help="steer.py's vectors, to compare with")
    w = sub.add_parser('write', parents=[common])
    w.add_argument('--steer', action='append', default=[], metavar='NAME:LAYER:ALPHA')
    w.add_argument('--prompt')
    w.add_argument('--system')
    w.add_argument('--temp', type=float, default=0.9)
    w.add_argument('--top-p', type=float, default=0.9)
    w.add_argument('--max-tokens', type=int, default=400)
    w.add_argument('--decay', type=int, default=DECAY)
    w.add_argument('--seed', type=int, default=1)
    for name in ('words', 'layers'):
        p = sub.add_parser(name, parents=[common])
        p.add_argument('--vector', default='first')
        p.add_argument('--layer', type=int, default=13)
        p.add_argument('--k', type=int, default=25)
    s = sub.add_parser('surprisal')
    s.add_argument('file', help='a sweep file from steer.py (runs/sweep-….md)')
    s.add_argument('--surprisal-model', default='gpt2')
    s.add_argument('--device')
    a = ap.parse_args()
    {'build': build, 'write': write, 'words': words, 'layers': layers, 'surprisal': surprisal}[a.cmd](a)


if __name__ == '__main__':
    main()
