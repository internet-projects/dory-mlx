"""Build an MLX nvfp4 Dory from NVIDIA's NVFP4 checkpoint (ModelOpt W4A16_NVFP4), keeping NVIDIA's 4-bit weights unchanged.
    python scripts/convert_nvfp4.py nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4 out-nvfp4             # 8-bit embeddings/head
    python scripts/convert_nvfp4.py nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4 out-nvfp4 --head-bits 16

NVIDIA stores 4-bit floats (E2M1) in blocks of 16 with an E4M3 scale per block and one fp32 scale per matrix. MLX's nvfp4
format uses the same blocks and block scales, so codes and scales are copied byte for byte (two 4-bit values per byte become
eight per uint32). MLX's nvfp4 matmul has no per-matrix scale. Dory cancels it almost everywhere: q and k are unit-normalised
per head, the gated attention output and silu(gate) * up are renormalised, and every mixer output goes through the normalised
residual update, so v, up, o_proj and down_proj scales drop out. The two that matter, the attention gate (g_proj) and the MLP
gate (gate_proj), are folded into Dory's per-channel gate scales: s_gate gets sqrt(scale) (it is squared in the model) and
suv_gate gets scale. q/k/v/g and gate/up are fused, as in the other builds."""
import argparse, json, os, shutil, struct
from pathlib import Path
import numpy as np
import mlx.core as mx
from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--head-bits", type=int, default=8, choices=[8, 16], help="embeddings and output head: 8-bit affine or bf16")
a = ap.parse_args()
src = Path(a.src) if Path(a.src).exists() else Path(snapshot_download(a.src))
dst = Path(a.dst); dst.mkdir(parents=True, exist_ok=True)

def read_safetensors(path):  # raw reader: handles F8_E4M3, which numpy cannot represent
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    return {k: (v["dtype"], v["shape"], mm[base + v["data_offsets"][0]: base + v["data_offsets"][1]])
            for k, v in hdr.items() if k != "__metadata__"}

T = {}
for f in sorted(src.glob("*.safetensors")):
    T.update(read_safetensors(f))
def bf16(k):
    d, shp, b = T[k]; assert d == "BF16", (k, d)
    return mx.array(np.frombuffer(b.tobytes(), dtype=np.uint16).reshape(shp)).view(mx.bfloat16)
def tensor_scale(k): return float(np.frombuffer(T[k][2].tobytes(), dtype=np.float32)[0])
def codes(k): return np.ascontiguousarray(np.frombuffer(T[k][2].tobytes(), dtype=np.uint8).reshape(T[k][1])).view(np.uint32)
def block_scales(k):
    assert T[k][0] == "F8_E4M3", k
    return np.frombuffer(T[k][2].tobytes(), dtype=np.uint8).reshape(T[k][1])
def fused(prefix, parts):
    return (mx.array(np.concatenate([codes(f"{prefix}.{p}.weight") for p in parts], 0)),
            mx.array(np.concatenate([block_scales(f"{prefix}.{p}.weight_scale") for p in parts], 0)))

cfg = json.load(open(src / "config.json"))
cfg.pop("quantization_config", None)
cfg.setdefault("eos_token_id", [2, 11])   # end of turn and end of text, as in the other builds
q = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
W = {}
for i, t in enumerate(cfg["layer_types"]):
    L = f"backbone.layers.{i}"; M = L + ".mixer"
    if t == "mlp":
        W[L + ".mlp_alpha"] = bf16(L + ".mlp_alpha"); W[M + ".suv_up"] = bf16(M + ".suv_up")
        W[M + ".gate_up_proj.weight"], W[M + ".gate_up_proj.scales"] = fused(M, ("gate_proj", "up_proj"))
        W[M + ".down_proj.weight"], W[M + ".down_proj.scales"] = fused(M, ("down_proj",))
        W[M + ".suv_gate"] = bf16(M + ".suv_gate").astype(mx.float32) * tensor_scale(M + ".gate_proj.weight_scale_2")
    else:
        W[L + ".attn_alpha"] = bf16(L + ".attn_alpha"); W[M + ".sqk"] = bf16(M + ".sqk")
        W[M + ".qkvg_proj.weight"], W[M + ".qkvg_proj.scales"] = fused(M, ("q_proj", "k_proj", "v_proj", "g_proj"))
        W[M + ".o_proj.weight"], W[M + ".o_proj.scales"] = fused(M, ("o_proj",))
        W[M + ".s_gate"] = bf16(M + ".s_gate").astype(mx.float32) * tensor_scale(M + ".g_proj.weight_scale_2") ** 0.5
W["logit_scale"] = bf16("lm_head.logit_scale")
for k, mod in (("backbone.embeddings.weight", "backbone.embeddings"), ("lm_head.weight", "lm_head")):
    if a.head_bits == 8:
        base = k[: -len(".weight")]
        W[base + ".weight"], W[base + ".scales"], W[base + ".biases"] = mx.quantize(bf16(k), 64, 8, mode="affine")
        q[mod] = {"group_size": 64, "bits": 8, "mode": "affine"}
    else:
        W[k] = bf16(k); q[mod] = False
mx.save_safetensors(str(dst / "model.safetensors"), W, metadata={"format": "mlx"})
cfg["quantization"] = q; cfg["quantization_config"] = q
json.dump(cfg, open(dst / "config.json", "w"), indent=2)
for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "generation_config.json"):
    if (src / f).exists(): shutil.copy(src / f, dst / f)
print("saved", dst, f"{os.path.getsize(dst / 'model.safetensors') / 1e9:.2f} GB")
