#!/usr/bin/env python3
"""Literary estrangement by activation steering, on a GGUF model run with llama.cpp.

After Vechtomova, French, Schneider, Poulin and Bos, "Activation Steering for Creative Estrangement: Generating
Evocative Narrative Through Controlled Disruption of Language Models" (ICCC 2026). A steering vector is a direction
in the model's hidden states: the average difference between how the model represents an estranged passage and a plain
one about the same scene. Added to the hidden states while the model writes, it pushes the writing towards
estrangement, without changing the prompt or the weights.

  build   reads pairs.jsonl, records each layer's hidden states for every passage, and saves the directions
          (vectors.npz), with a table of how consistent each layer's direction is (to choose the layer)
  write   writes from a prompt (or from a note of yours), steered by one or more vectors
  sweep   writes the same prompt at several strengths, side by side in a markdown file, to find the zone where the
          text is estranged and still reads

Ollama can't do this (it gives no access to hidden states); llama.cpp, which Ollama is built on, can. This script uses
the same GGUF file Ollama downloaded, through llama-cpp-python. See README.md.
"""
import argparse, ctypes, glob, json, math, os, re, subprocess, sys, time
import numpy as np
import llama_cpp as L

HERE = os.path.dirname(os.path.abspath(__file__))
POOL = 32           # the hidden states of a passage's last 32 tokens are averaged (as in the paper)
DECAY = 200         # steering falls from full strength to zero over the first 200 tokens written (cosine)
DEFAULT_MODEL = 'hf.co/NousResearch/Hermes-2-Pro-Llama-3-8B-GGUF:Q5_K_M'
_quiet = None


# ---------- the model ----------

def resolve_model(name):
    """A GGUF path, or an Ollama model name (then its file is found with `ollama show --modelfile`)."""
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
    sys.exit(f'Could not find the model file for "{name}". Give the path of a .gguf file with --model, or the name of '
             f'a model Ollama has pulled (ollama list).')


class Model:
    def __init__(self, name, gpu_layers=-1, n_ctx=2048, verbose=False):
        path = resolve_model(name)
        if not verbose:
            global _quiet
            _quiet = L.llama_log_callback(lambda level, text, data: None)    # (kept, so it isn't collected)
            L.llama_log_set(_quiet, ctypes.c_void_p(0))
        L.llama_backend_init()
        mp = L.llama_model_default_params()
        mp.n_gpu_layers = 999 if gpu_layers < 0 else gpu_layers
        self.model = L.llama_model_load_from_file(path.encode(), mp)
        if not self.model:
            sys.exit(f'Could not load {path}')
        self.path, self.n_ctx = path, n_ctx
        self.vocab = L.llama_model_get_vocab(self.model)
        self.n_layer = L.llama_model_n_layer(self.model)
        self.n_embd = L.llama_model_n_embd(self.model)
        self.n_vocab = L.llama_vocab_n_tokens(self.vocab)

    def context(self, capture=None):
        cp = L.llama_context_default_params()
        cp.n_ctx = self.n_ctx
        cp.n_batch = cp.n_ubatch = min(512, self.n_ctx)
        if capture is not None:
            cp.cb_eval = capture.callback
            cp.cb_eval_user_data = None
        ctx = L.llama_init_from_model(self.model, cp)
        if not ctx:
            sys.exit('Could not make a llama.cpp context')
        return ctx

    def tokens(self, text, special=False):
        b = text.encode()
        buf = (L.llama_token * (len(b) + 16))()
        n = L.llama_tokenize(self.vocab, b, len(b), buf, len(buf), True, special)
        if n < 0:
            sys.exit('Could not tokenize the text')
        return list(buf[:n])

    def piece(self, tok):
        buf = ctypes.create_string_buffer(64)
        n = L.llama_token_to_piece(self.vocab, tok, buf, len(buf), 0, False)
        return buf.raw[:max(n, 0)]

    def chat(self, user, system=None):
        """The prompt in the model's own chat format (Hermes 2 Pro: ChatML)."""
        msgs = ([('system', system)] if system else []) + [('user', user)]
        arr = (L.llama_chat_message * len(msgs))(*[L.llama_chat_message(r.encode(), c.encode()) for r, c in msgs])
        tmpl = L.llama_model_chat_template(self.model, None)
        if tmpl:
            size = sum(len(c.encode()) for _, c in msgs) + 1024
            for _ in range(2):
                buf = ctypes.create_string_buffer(size)
                n = L.llama_chat_apply_template(tmpl, arr, len(msgs), True, buf, len(buf))
                if 0 < n <= len(buf):
                    return buf.raw[:n].decode('utf-8', 'replace')
                size = n + 1                     # (too small: once more, at the size it asked for)
        return ''.join(f'<|im_start|>{r}\n{c}<|im_end|>\n' for r, c in msgs) + '<|im_start|>assistant\n'


def clear(ctx):
    L.llama_memory_clear(L.llama_get_memory(ctx), True)


# ---------- reading the hidden states (the outputs of each layer, `l_out-N` in llama.cpp) ----------

_ggml = None
def ggml():
    global _ggml
    if _ggml is None:
        libdir = os.path.join(os.path.dirname(L.__file__), 'lib')
        found = [p for p in glob.glob(os.path.join(libdir, '*ggml-base*')) if re.search(r'\.(so|dylib|dll)(\.\d+)*$', p)]
        if not found:
            sys.exit(f'Could not find the ggml-base library in {libdir}')
        g = ctypes.CDLL(sorted(found, key=len)[0])
        g.ggml_get_name.restype, g.ggml_get_name.argtypes = ctypes.c_char_p, [ctypes.c_void_p]
        g.ggml_nelements.restype, g.ggml_nelements.argtypes = ctypes.c_int64, [ctypes.c_void_p]
        g.ggml_nbytes.restype, g.ggml_nbytes.argtypes = ctypes.c_size_t, [ctypes.c_void_p]
        g.ggml_is_contiguous.restype, g.ggml_is_contiguous.argtypes = ctypes.c_bool, [ctypes.c_void_p]
        g.ggml_backend_tensor_get.restype = None
        g.ggml_backend_tensor_get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        _ggml = g
    return _ggml


class Capture:
    """Keeps the output of every layer (or of the layers asked for) of the last decode, as [tokens, n_embd]."""
    NAME = re.compile(rb'l_out-(\d+)')

    def __init__(self, n_embd, layers=None):
        self.n_embd, self.layers, self.got = n_embd, layers, {}
        self.g = ggml()
        self.callback = L.ggml_backend_sched_eval_callback(self._cb)    # (kept here, so it isn't collected)

    def _cb(self, t, ask, _):
        m = self.NAME.fullmatch(self.g.ggml_get_name(t) or b'')
        il = int(m.group(1)) if m else None
        if ask:
            return il is not None and (self.layers is None or il in self.layers)
        if il is not None:
            n = self.g.ggml_nelements(t)
            if self.g.ggml_nbytes(t) == 4 * n and self.g.ggml_is_contiguous(t) and n % self.n_embd == 0:
                a = np.empty(n, np.float32)
                self.g.ggml_backend_tensor_get(t, a.ctypes.data, 0, 4 * n)
                self.got.setdefault(il, []).append(a.reshape(-1, self.n_embd))
        return True

    def take(self):
        out = {il: np.concatenate(v, 0) for il, v in self.got.items()}
        self.got = {}
        return out


def hidden(m, ctx, cap, text):
    """Every layer's output for a passage, averaged over its last POOL tokens: [n_layer, n_embd]."""
    toks = m.tokens(text)
    clear(ctx)
    batch = L.llama_batch_init(len(toks), 0, 1)
    try:
        batch.n_tokens = len(toks)
        for i, t in enumerate(toks):
            batch.token[i], batch.pos[i], batch.n_seq_id[i] = t, i, 1
            batch.seq_id[i][0] = 0
            batch.logits[i] = True             # (every token is an output, so the last layer keeps all of them)
        if L.llama_decode(ctx, batch) != 0:
            sys.exit('llama_decode failed')
    finally:
        L.llama_batch_free(batch)
    got = cap.take()
    if len(got) != m.n_layer:
        sys.exit(f'Read {len(got)} of {m.n_layer} layers: this llama.cpp names its layer outputs differently')
    return np.stack([got[il][-POOL:].mean(0) for il in range(m.n_layer)]), len(toks)


# ---------- build ----------

def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1, n)


def mean_cos(rows):
    """The average cosine between every two of the rows (per layer): rows [k, n_layer, n_embd]."""
    u = unit(rows)
    k = u.shape[0]
    if k < 2:
        return np.full(u.shape[1], np.nan)
    s = np.einsum('ild,jld->lij', u, u)
    return (s.sum((1, 2)) - k) / (k * (k - 1))


def build(a):
    m = Model(a.model, a.gpu_layers, verbose=a.verbose)
    pairs = [json.loads(x) for x in open(a.pairs, encoding='utf-8') if x.strip()]
    cap = Capture(m.n_embd)
    ctx = m.context(cap)
    print(f'{os.path.basename(m.path)}: {m.n_layer} layers of {m.n_embd}. Reading {len(pairs)} pairs…', flush=True)
    diffs, norms, t0 = [], [], time.time()
    for i, p in enumerate(pairs):
        hp, n1 = hidden(m, ctx, cap, p['plain'])
        hs, n2 = hidden(m, ctx, cap, p['strange'])
        if min(n1, n2) < POOL:
            print(f'  (pair {i + 1} is shorter than {POOL} tokens: averaged over what there is)')
        diffs.append(hs - hp)
        norms += [np.linalg.norm(hp, axis=-1), np.linalg.norm(hs, axis=-1)]
        if (i + 1) % 8 == 0 or i + 1 == len(pairs):
            print(f'  {i + 1}/{len(pairs)}  ({time.time() - t0:.0f} s)', flush=True)
    L.llama_free(ctx)
    D, hnorm = np.stack(diffs), np.mean(norms, 0)            # [pairs, layers, embd], [layers]
    out, table = {'hidden_norm': hnorm.astype(np.float32)}, {}
    for order, name in ((1, 'first'), (2, 'second')):
        idx = [i for i, p in enumerate(pairs) if p.get('order', 1) == order]
        if not idx:
            continue
        sets = sorted({pairs[i]['set'] for i in idx})
        mean = D[idx].mean(0)
        out[name] = unit(mean).astype(np.float32)
        set_means = []
        for s in sets:
            js = [i for i in idx if pairs[i]['set'] == s]
            sm = D[js].mean(0)
            set_means.append(sm)
            out[f'{name}_{s}'] = unit(sm).astype(np.float32)
        cons = np.nanmean([mean_cos(D[[i for i in idx if pairs[i]['set'] == s]]) for s in sets], 0)
        align = mean_cos(np.stack(set_means))
        table[name] = {'norm': np.linalg.norm(mean, axis=-1), 'rel': np.linalg.norm(mean, axis=-1) / hnorm,
                       'consistency': cons, 'alignment': align, 'sets': sets}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **out)
    # the table: the layer where the pairs agree most (consistency) and the sets point the same way (alignment)
    print(f'\nSaved {a.out}: ' + ', '.join(k for k in out if k != 'hidden_norm'))
    print('\nlayer  hidden  ' + '  '.join(f'{n}: norm  rel  consist  align' for n in table))
    for il in range(m.n_layer):
        row = '  '.join(f'{" " * len(n)}  {t["norm"][il]:5.2f} {t["rel"][il]:4.2f}  {t["consistency"][il]:6.3f} {t["alignment"][il]:6.3f}'
                        for n, t in table.items())
        print(f'{il:5}  {hnorm[il]:6.1f}  {row}')
    summary = {'model': os.path.basename(m.path), 'n_layer': m.n_layer, 'pairs': len(pairs)}
    for n, t in table.items():
        score = np.nan_to_num(t['consistency']) + np.nan_to_num(t['alignment'])
        score[: m.n_layer // 5] = -9          # (the first layers are left out: their differences are mostly the words)
        best = int(np.argmax(score))
        summary[n] = {'best_layer': best, 'sets': t['sets'], **{k: [round(float(x), 4) for x in t[k]] for k in ('norm', 'rel', 'consistency', 'alignment')}}
        print(f'\n{n}-order vector: consistency + alignment peak at layer {best} '
              f'(consistency {t["consistency"][best]:.3f}, alignment {t["alignment"][best]:.3f}; the hidden state there is '
              f'about {hnorm[best]:.0f} long).')
    with open(os.path.splitext(a.out)[0] + '.json', 'w') as f:
        json.dump(summary, f, indent=1)
    print('\nNext: python steer.py sweep --steer first:LAYER --alphas 0,2,4,6,7.5,8 (with the layer above).')


# ---------- write ----------

def parse_steer(spec, vecs):
    """NAME:LAYER[:ALPHA], e.g. first:13:6 or second_wrongness:14:4.5."""
    parts = spec.split(':')
    if len(parts) not in (2, 3) or parts[0] not in vecs:
        sys.exit(f'--steer {spec}: give NAME:LAYER:ALPHA, NAME one of {", ".join(k for k in vecs if k != "hidden_norm")}')
    return parts[0], int(parts[1]), float(parts[2]) if len(parts) == 3 else None


def sample(logits, temp, top_p, rng):
    if temp <= 0:
        return int(np.argmax(logits))
    z = logits.astype(np.float64) / temp
    p = np.exp(z - z.max())
    p /= p.sum()
    order = np.argsort(-p)
    keep = order[: int(np.searchsorted(np.cumsum(p[order]), top_p)) + 1]
    q = p[keep] / p[keep].sum()
    return int(keep[rng.choice(len(keep), p=q)])


def set_cvec(m, ctx, buf, lo, hi):
    f = getattr(L, 'llama_set_adapter_cvec', None) or getattr(L, 'llama_apply_adapter_cvec')
    ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    if f(ctx, ptr, buf.size, m.n_embd, lo, hi) != 0:
        sys.exit('Could not set the control vector')


def write_one(m, ctx, prompt, steer, vecs, a, seed, on_token=None):
    """One text. steer: [(name, layer, alpha)]. The prompt is read unsteered; each token written is steered at
    alpha * s(t), s falling from 1 to 0 over DECAY tokens (cosine), as in the paper."""
    clear(ctx)
    buf = np.zeros((m.n_layer - 1) * m.n_embd, np.float32)     # (llama.cpp's control vector starts at layer 1)
    dirs = [(il, alpha * vecs[name][il]) for name, il, alpha in steer if alpha]
    for il, _ in dirs:
        if not 1 <= il < m.n_layer:
            sys.exit(f'Layer {il}: steer layers 1 to {m.n_layer - 1}')
    lo, hi = (min(il for il, _ in dirs), max(il for il, _ in dirs)) if dirs else (0, 0)
    if dirs:
        set_cvec(m, ctx, buf, lo, hi)                            # zero while the prompt is read
    toks = m.tokens(m.chat(prompt, a.system), special=True)
    arr = (L.llama_token * len(toks))(*toks)
    if L.llama_decode(ctx, L.llama_batch_get_one(arr, len(toks))) != 0:
        sys.exit('The prompt is too long for the context (--ctx)')
    rng, out = np.random.default_rng(seed), []
    for t in range(a.max_tokens):
        logits = np.ctypeslib.as_array(L.llama_get_logits_ith(ctx, -1), shape=(m.n_vocab,))
        tok = sample(logits, a.temp, a.top_p, rng)
        if L.llama_vocab_is_eog(m.vocab, tok):
            break
        out.append(tok)
        if on_token:
            on_token(m.piece(tok))
        if dirs:
            s = 0.5 * (1 + math.cos(math.pi * t / a.decay)) if t < a.decay else 0.0
            buf[:] = 0
            for il, v in dirs:
                buf[(il - 1) * m.n_embd: il * m.n_embd] += s * v
            set_cvec(m, ctx, buf, lo, hi)
        one = (L.llama_token * 1)(tok)
        if L.llama_decode(ctx, L.llama_batch_get_one(one, 1)) != 0:
            break                                                # (context full)
    return b''.join(m.piece(t) for t in out).decode('utf-8', 'replace').strip()


def prompt_of(a):
    if a.note:
        note = open(a.note, encoding='utf-8').read().strip()
        return (f'Here is something someone wrote:\n\n{note}\n\nWrite a short passage of prose about the same things, '
                f'in the first person, as if it happened to you.')
    if a.prompt:
        return a.prompt
    return 'Write a short story about someone waiting for public transit after work.'


def load_vecs(a):
    if not os.path.isfile(a.vectors):
        sys.exit(f'No {a.vectors}: run `python steer.py build` first.')
    return dict(np.load(a.vectors))


def label(steer):
    return ' + '.join(f'{n} at layer {il}, α {al:g}' for n, il, al in steer if al) or 'unsteered'


def write(a):
    vecs = load_vecs(a)
    steer = [parse_steer(s, vecs) for s in a.steer]
    if any(al is None for _, _, al in steer):
        sys.exit('--steer needs a strength here: NAME:LAYER:ALPHA')
    m = Model(a.model, a.gpu_layers, a.ctx, a.verbose)
    ctx = m.context()
    prompt = prompt_of(a)
    print(f'[{label(steer)}; temperature {a.temp}, top-p {a.top_p}, seed {a.seed}]\n', flush=True)
    write_one(m, ctx, prompt, steer, vecs, a, a.seed, on_token=lambda b: (sys.stdout.buffer.write(b), sys.stdout.flush()))
    print()
    L.llama_free(ctx)


def sweep(a):
    vecs = load_vecs(a)
    steer = [parse_steer(s, vecs) for s in a.steer]
    moving = [i for i, (_, _, al) in enumerate(steer) if al is None]
    if len(moving) != 1:
        sys.exit('Leave the strength off exactly one --steer: that one is swept (e.g. --steer first:13:6 --steer second:14).')
    m = Model(a.model, a.gpu_layers, a.ctx, a.verbose)
    ctx = m.context()
    prompt, alphas, seeds = prompt_of(a), [float(x) for x in a.alphas.split(',')], [int(x) for x in a.seeds.split(',')]
    os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
    path = a.out or os.path.join(HERE, 'runs', time.strftime('sweep-%Y%m%d-%H%M%S.md'))
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'# Sweep\n\nModel: {os.path.basename(m.path)}  \nPrompt: {prompt}  \n'
                f'Temperature {a.temp}, top-p {a.top_p}, decay over {a.decay} tokens, at most {a.max_tokens} tokens.\n')
        for alpha in alphas:
            run = list(steer)
            n, il, _ = run[moving[0]]
            run[moving[0]] = (n, il, alpha)
            for seed in seeds:
                t0 = time.time()
                text = write_one(m, ctx, prompt, run, vecs, a, seed)
                head = f'{label(run)}, seed {seed}'
                f.write(f'\n## {head}\n\n{text}\n')
                f.flush()
                print(f'— {head} ({time.time() - t0:.0f} s)\n{text[:400]}{"…" if len(text) > 400 else ""}\n', flush=True)
    L.llama_free(ctx)
    print(f'All of it: {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--model', default=DEFAULT_MODEL, help='a .gguf file, or an Ollama model name (default: %(default)s)')
    common.add_argument('--vectors', default=os.path.join(HERE, 'vectors.npz'))
    common.add_argument('--gpu-layers', type=int, default=-1, help='layers on the GPU (-1: all; 0: CPU only)')
    common.add_argument('--verbose', action='store_true', help="show llama.cpp's log")
    b = sub.add_parser('build', parents=[common], help='make the steering vectors from pairs.jsonl')
    b.add_argument('--pairs', default=os.path.join(HERE, 'pairs.jsonl'))
    b.add_argument('--out', default=None)
    for name, helptext in (('write', 'write one text, steered'), ('sweep', 'write at several strengths, into runs/')):
        p = sub.add_parser(name, parents=[common], help=helptext)
        p.add_argument('--steer', action='append', default=[], metavar='NAME:LAYER:ALPHA',
                       help='a vector, the layer it is added at, and its strength; give it twice for dual-layer steering')
        p.add_argument('--prompt', help='what to ask for (default: the paper\'s public-transit story)')
        p.add_argument('--note', help='a text file of yours (an Archive note): the model writes about the same things')
        p.add_argument('--system', help='a system prompt (default: none)')
        p.add_argument('--temp', type=float, default=0.9)
        p.add_argument('--top-p', type=float, default=0.9)
        p.add_argument('--max-tokens', type=int, default=400)
        p.add_argument('--decay', type=int, default=DECAY, help='tokens over which the steering fades to zero')
        p.add_argument('--ctx', type=int, default=2048)
        if name == 'write':
            p.add_argument('--seed', type=int, default=1)
        else:
            p.add_argument('--alphas', default='0,2,4,6,7.5,8')
            p.add_argument('--seeds', default='1')
            p.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.cmd == 'build':
        a.out = a.out or a.vectors
        build(a)
    elif a.cmd == 'write':
        write(a)
    else:
        sweep(a)


if __name__ == '__main__':
    main()
