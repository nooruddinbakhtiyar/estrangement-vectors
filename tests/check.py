"""Checks that steer.py reads and steers the hidden states it means to, on the tiny model from make_tiny.py:

1. the hidden states it reads are the real ones: the last layer's, normed and projected, give llama.cpp's logits;
2. the prompt is read unsteered, and alpha 0 writes the same text as no steering;
3. the vector lands at exactly the layer named (the layers below it don't change), at alpha * s(t) for each token.

    python tests/check.py tests/tiny.gguf
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import steer as S
import llama_cpp as L
from gguf import GGUFReader

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tiny.gguf')
m = S.Model(path, gpu_layers=0)
W = {t.name: np.array(t.data) for t in GGUFReader(path).tensors if t.name in ('output.weight', 'output_norm.weight')}
eps = float(GGUFReader(path).fields['llama.attention.layer_norm_rms_epsilon'].parts[-1][0])
failed = 0
def check(ok, what):
    global failed
    print(('ok    ' if ok else 'FAIL  ') + what)
    failed += not ok

# 1
cap = S.Capture(m.n_embd); ctx = m.context(cap)
toks = m.tokens('The kettle clicked off and I poured the water over the leaves.')
S.clear(ctx); arr = (L.llama_token * len(toks))(*toks)
assert L.llama_decode(ctx, L.llama_batch_get_one(arr, len(toks))) == 0
h = cap.take()[m.n_layer - 1][-1].astype(np.float64)
logits = W['output.weight'] @ (h / np.sqrt((h * h).mean() + eps) * W['output_norm.weight'])
theirs = np.ctypeslib.as_array(L.llama_get_logits_ith(ctx, -1), shape=(m.n_vocab,))
diff = float(np.abs(logits - theirs).max())
check(diff < 1e-3, f'1. the hidden state read gives llama.cpp\'s logits (max difference {diff:.1e})')
hid, n = S.hidden(m, ctx, cap, 'The kettle clicked off and I poured the water over the leaves.')
check(hid.shape == (m.n_layer, m.n_embd), f'   build reads every layer: {hid.shape} from {n} tokens')
L.llama_free(ctx)

# 2
class A: system = None; temp = 0.9; top_p = 0.9; max_tokens = 12; decay = 8
LAYER, ALPHA = m.n_layer // 2 - 2, 3.0
d = np.random.default_rng(1).standard_normal(m.n_embd).astype(np.float32); d /= np.linalg.norm(d)
vecs = {'v': np.tile(d, (m.n_layer, 1))}
def run(steer):
    cap = S.Capture(m.n_embd); ctx = m.context(cap); rows, orig = [], L.llama_decode
    def dec(c, b):
        r = orig(c, b); rows.append({k: v[-1].copy() for k, v in cap.take().items()}); return r
    L.llama_decode = dec
    try:
        text = S.write_one(m, ctx, 'Write a short story.', steer, vecs, A, seed=3)
    finally:
        L.llama_decode = orig
    L.llama_free(ctx)
    return text, rows
t0, r0 = run([]); tz, _ = run([('v', LAYER, 0.0)]); t1, r1 = run([('v', LAYER, ALPHA)])
check(t0 == tz, '2. alpha 0 writes the same text as no steering')
check(all(np.allclose(r0[0][k], r1[0][k]) for k in r0[0]), '   the prompt is read unsteered')
check(t0 != t1, '   steering changes the text')

# 3 (the same tokens fed with and without the vector, so their hidden states can be compared)
def fixed(alpha, seq):
    cap = S.Capture(m.n_embd); ctx = m.context(cap)
    buf = np.zeros((m.n_layer - 1) * m.n_embd, np.float32)
    S.set_cvec(m, ctx, buf, LAYER, LAYER)
    p = m.tokens(m.chat('Write a short story.'), special=True); arr = (L.llama_token * len(p))(*p)
    L.llama_decode(ctx, L.llama_batch_get_one(arr, len(p))); cap.take(); out = []
    for t, tok in enumerate(seq):
        s = 0.5 * (1 + math.cos(math.pi * t / A.decay)) if t < A.decay else 0.0
        buf[:] = 0; buf[(LAYER - 1) * m.n_embd: LAYER * m.n_embd] = alpha * s * d
        S.set_cvec(m, ctx, buf, LAYER, LAYER)
        one = (L.llama_token * 1)(tok); L.llama_decode(ctx, L.llama_batch_get_one(one, 1))
        out.append({k: v[-1].copy() for k, v in cap.take().items()})
    L.llama_free(ctx)
    return out
seq = m.tokens(' the bus was late and the bus was early')[1:]
f0, f1 = fixed(0.0, seq), fixed(ALPHA, seq)
worst_len = worst_below = 0.0; worst_cos = 1.0
for t in range(len(seq)):
    s = 0.5 * (1 + math.cos(math.pi * t / A.decay)) if t < A.decay else 0.0
    at = f1[t][LAYER] - f0[t][LAYER]
    worst_len = max(worst_len, abs(float(np.linalg.norm(at)) - ALPHA * s))
    if s > 0: worst_cos = min(worst_cos, float(at @ d / np.linalg.norm(at)))
    worst_below = max(worst_below, max(float(np.abs(f1[t][k] - f0[t][k]).max()) for k in range(LAYER)))
check(worst_len < 1e-3 and worst_cos > 0.9999, f'3. at layer {LAYER} each token gets alpha·s(t)·d (worst length error {worst_len:.1e}, worst cosine {worst_cos:.6f})')
check(worst_below == 0.0, f'   the layers below it are untouched (largest change {worst_below:.1e})')
print('\nAll checks passed.' if not failed else f'\n{failed} check(s) failed.')
sys.exit(1 if failed else 0)
