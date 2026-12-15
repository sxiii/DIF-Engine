"""Reference forward for Dream-Coder: dump hidden states + logits to compare with dif-engine.

Usage: python3 ref-dream.py [model_dir]
Writes /tmp/ref-dream.json with hidden norms/cosines per layer and logits at chosen positions.
"""
import json
import sys

import torch
from transformers import AutoTokenizer, AutoModel

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else "models/dream-base-hf"
PROMPT = "def hello():"
MAX_LEN = 64
N_MASK = MAX_LEN - 3  # prompt is 3 tokens

tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
model = AutoModel.from_pretrained(
    MODEL_DIR, trust_remote_code=True, torch_dtype=torch.float32, device_map="cpu"
)
model.eval()

ids = tok.encode(PROMPT, add_special_tokens=False)
print("prompt ids:", ids)
seq = ids + [model.config.mask_token_id] * (MAX_LEN - len(ids))
input_ids = torch.tensor([seq])

# Hook every layer to capture hidden states
hs = {}
def hook(name):
    def fn(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        hs[name] = h.detach()
    return fn

handles = []
for i, layer in enumerate(model.model.layers):
    handles.append(layer.register_forward_hook(hook(f"layer{i}")))

with torch.no_grad():
    out = model(input_ids, output_hidden_states=True)

hidden = out.hidden_states  # (n_layers+1, 1, seq, hidden)

def cos(a, b):
    a, b = a.flatten().float(), b.flatten().float()
    return float(torch.dot(a, b) / (a.norm() * b.norm()))

res = {"prompt_ids": ids, "layers": []}
for li in range(len(hidden) - 1):
    h = hidden[li + 1][0]  # [seq, hidden]
    res["layers"].append({
        "layer": li,
        "norm_last": float(h[-1].norm()),
        "cos_0_2": cos(h[0], h[2]),
        "norm_p0": float(h[0].norm()),
        "norm_p2": float(h[2].norm()),
    })

# Extra layer-0 intermediates via a manual re-run of the first layer
import transformers
L0 = model.model.layers[0]
emb = model.model.embed_tokens(input_ids)  # [1, seq, hidden]
x = emb[0]  # [seq, hidden]
res["emb_norms"] = [float(x[i].norm()) for i in range(min(4, len(ids)))]
hn = L0.input_layernorm(x)
res["l0_normed_x0_norm"] = float(hn[0].norm())
q = L0.self_attn.q_proj(hn)
k = L0.self_attn.k_proj(hn)
v = L0.self_attn.v_proj(hn)
res["l0_q_norms"] = [float(q[0, h * 128:(h + 1) * 128].norm()) for h in range(3)]
res["l0_k_norms"] = [float(k[0, h * 128:(h + 1) * 128].norm()) for h in range(4)]
res["l0_v_norms"] = [float(v[0, h * 128:(h + 1) * 128].norm()) for h in range(4)]
res["l0_q_bias"] = [float(b) for b in L0.self_attn.q_proj.bias[:4]]
res["l0_k_bias_norm"] = float(L0.self_attn.k_proj.bias.norm())
# rope
pos_ids = torch.arange(len(seq)).unsqueeze(0)
import math
inv_freq = getattr(model.config, "rope_theta", 1000000.0)
res["l0_rope_theta"] = inv_freq

# post-rope q head 0 first values, and attention output
cos, sin = L0.self_attn.rotary_emb(v, pos_ids)
qs = q.view(1, len(seq), 28, 128)[0]
ks = k.view(1, len(seq), 4, 128)[0]
c2 = cos[0].unsqueeze(1)
s2 = sin[0].unsqueeze(1)
def rot_half(t):
    h = t.shape[-1] // 2
    return torch.cat([-t[..., h:], t[..., :h]], dim=-1)
q_rope = qs * c2 + rot_half(qs) * s2
k_rope = ks * c2 + rot_half(ks) * s2
res["l0_qrope_head0_p0_first6"] = [float(x) for x in q_rope[0, 0, :6]]
res["l0_qrope_head0_p1_first6"] = [float(x) for x in q_rope[1, 0, :6]]
# attention (manual, no mask)
ks_r = k_rope.repeat_interleave(7, dim=1)
vs_r = v.view(1, len(seq), 4, 128)[0].repeat_interleave(7, dim=1)
scores = torch.matmul(q_rope.permute(1, 0, 2), ks_r.permute(1, 2, 0)) / math.sqrt(128)
res["l0_scores_row0_first8"] = [float(x) for x in scores[0, 0, :8]]
res["l0_scores_row0_max_min"] = [float(scores[0, 0].max()), float(scores[0, 0].min())]
probs = torch.softmax(scores, dim=-1)
res["l0_probs_row0_max"] = float(probs[0, 0].max())
attn_out = torch.matmul(probs, vs_r.transpose(0, 1))  # [28, seq, 128]
res["l0_attn_out_norm_p0"] = float(attn_out[:, 0, :].reshape(-1).norm())
res["l0_attn_out_cos02"] = float(torch.dot(attn_out[:, 0, :].flatten(), attn_out[:, 2, :].flatten()) / (attn_out[:, 0, :].flatten().norm() * attn_out[:, 2, :].flatten().norm()))

# o_proj + attention residual
o_out = L0.self_attn.o_proj(attn_out.permute(1, 0, 2).reshape(len(seq), -1))  # [seq, hidden]
def stats3(t):
    a, b = t[0], t[2]
    return {
        "p0": float(t[0].norm()), "p2": float(t[2].norm()), "last": float(t[-1].norm()),
        "cos02": float(torch.dot(a, b) / (a.norm() * b.norm())),
    }
res["l0_o_out"] = stats3(o_out)
resid = x + o_out
res["l0_after_attn_residual"] = stats3(resid)
# FFN
import torch.nn.functional as F
h2 = L0.post_attention_layernorm(resid)
res["l0_ffn_normed"] = {"p0": float(h2[0].norm()), "p2": float(h2[2].norm())}
g = L0.mlp.gate_proj(h2)
u = L0.mlp.up_proj(h2)
ffn = L0.mlp.down_proj(F.silu(g) * u)
res["l0_ffn_out"] = stats3(ffn)
res["l0_after_ffn_residual"] = stats3(resid + ffn)

# logits: Dream shift — position pos reads hidden[pos-1], pos 0 reads itself
logits = out.logits[0]  # [seq, vocab]
shifted = torch.cat([logits[:1], logits[:-1]], dim=0)
pos = len(ids)  # first masked position
top = torch.topk(shifted[pos], 8)
res["first_masked_pos"] = pos
res["top_logits"] = [
    {"id": int(i), "logit": float(v), "text": tok.decode([int(i)])}
    for v, i in zip(top.values, top.indices)
]
res["logit_norm"] = float(shifted[pos].norm())

with open("/tmp/ref-dream.json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1)[:2000])