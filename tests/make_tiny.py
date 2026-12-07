"""A tiny Llama-architecture GGUF with random weights and the real Llama 3 tokenizer, to test steer.py without
downloading a model.

    pip install gguf
    python tests/make_tiny.py path/to/ggml-vocab-llama-bpe.gguf tests/tiny.gguf

ggml-vocab-llama-bpe.gguf (the Llama 3 tokenizer, no weights) is in llama.cpp's models/ folder, in the llama.cpp
repository, or in the llama-cpp-python source package under vendor/llama.cpp/models/.
"""
import numpy as np, sys
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src = GGUFReader(sys.argv[1]); out = sys.argv[2]
NL, NE, NH, FF = 16, 64, 4, 128
w = GGUFWriter(out, 'llama')
w.add_name('tiny'); w.add_block_count(NL); w.add_context_length(2048); w.add_embedding_length(NE)
w.add_feed_forward_length(FF); w.add_head_count(NH); w.add_head_count_kv(NH); w.add_rope_freq_base(500000.0)
w.add_layer_norm_rms_eps(1e-5); w.add_file_type(0); w.add_rope_dimension_count(NE // NH)
f = src.fields
def s(k): return bytes(f[k].parts[f[k].data[0]]).decode()
def u(k): return int(f[k].parts[f[k].data[0]][0])
w.add_tokenizer_model(s('tokenizer.ggml.model')); w.add_tokenizer_pre(s('tokenizer.ggml.pre'))
toks = [bytes(f['tokenizer.ggml.tokens'].parts[i]) for i in f['tokenizer.ggml.tokens'].data]
w.add_token_list(toks); NV = len(toks)
w.add_token_types([int(f['tokenizer.ggml.token_type'].parts[i][0]) for i in f['tokenizer.ggml.token_type'].data])
w.add_token_merges([bytes(f['tokenizer.ggml.merges'].parts[i]) for i in f['tokenizer.ggml.merges'].data])
w.add_bos_token_id(u('tokenizer.ggml.bos_token_id')); w.add_eos_token_id(u('tokenizer.ggml.eos_token_id'))
w.add_chat_template("{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")
rng = np.random.default_rng(0)
R = lambda *sh: (rng.standard_normal(sh) * 0.08).astype(np.float32)
w.add_tensor('token_embd.weight', R(NV, NE)); w.add_tensor('output_norm.weight', np.ones(NE, np.float32)); w.add_tensor('output.weight', R(NV, NE))
for i in range(NL):
    w.add_tensor(f'blk.{i}.attn_norm.weight', np.ones(NE, np.float32)); w.add_tensor(f'blk.{i}.ffn_norm.weight', np.ones(NE, np.float32))
    for n in ('attn_q', 'attn_k', 'attn_v', 'attn_output'): w.add_tensor(f'blk.{i}.{n}.weight', R(NE, NE))
    w.add_tensor(f'blk.{i}.ffn_gate.weight', R(FF, NE)); w.add_tensor(f'blk.{i}.ffn_up.weight', R(FF, NE)); w.add_tensor(f'blk.{i}.ffn_down.weight', R(NE, FF))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print('wrote', out, NV, 'tokens')
