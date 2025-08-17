#!/usr/bin/env python3
"""Export a (toy) Qwen‑3 model to ONNX **with单节点RoPE (RotaryEmbedding‑23)**

更新日志
========
* 修复 `onnx.version` 报 `AttributeError`——改用 `onnx.__version__` 检查版本。
* 其余逻辑保持不变：猴补 RoPE、opset 23 默认、导出后自动验证。
"""

import argparse
import sys
from pathlib import Path

import torch
import onnx
from packaging import version as pkg_version

# ────────────────────────────────────────────────────────────────────────────
# 0. 本地 src/ 可选加入 sys.path

def add_local_src_to_syspath():
    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if src_path.exists() and str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))


# ────────────────────────────────────────────────────────────────────────────
# 1. Patch HF 的 RoPE → 单节点 RotaryEmbedding

from torch.onnx import ops as onnx_ops

try:
    from transformers.models.qwen3 import modeling_qwen3
except ImportError:
    sys.exit("❌ 未找到 transformers.models.qwen3，请先安装最新版 transformers！")


def patched_apply_rotary_pos_emb(q, k, cos, sin, position_ids, interleaved=False):
    num_heads = q.shape[-2]
    return onnx_ops.core.RotaryEmbedding(
        q,
        k,
        cos,
        sin,
        position_ids,
        num_heads=num_heads,
        rotary_embedding_dim=0,
        interleaved=int(interleaved),
    )

# 将 HF 原函数替换为单节点实现
modeling_qwen3.apply_rotary_pos_emb = patched_apply_rotary_pos_emb


# ────────────────────────────────────────────────────────────────────────────
# 2. 构建随机初始化的 toy Qwen‑3


def build_qwen3_model():
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    cfg = Qwen3Config(
        vocab_size=151936,
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        hidden_act="silu",
        max_position_embeddings=40960,
        use_cache=False,
        rope_theta=1_000_000.0,
        attention_dropout=0.0,
    )
    model = Qwen3ForCausalLM(cfg).to(torch.float32)
    model.config.attn_implementation = "eager"
    model.eval()
    return model


# ────────────────────────────────────────────────────────────────────────────
# 3. 构造固定形状假输入

def build_static_inputs(batch: int, seq: int, device: torch.device):
    ids = torch.zeros((batch, seq), dtype=torch.long, device=device)
    mask_bool = torch.tril(torch.ones((seq, seq), dtype=torch.bool, device=device))
    mask4d = torch.where(mask_bool, 0.0, float("-inf")).unsqueeze(0).unsqueeze(0)
    mask4d = mask4d.expand(batch, 1, seq, seq)
    pos_ids = torch.arange(seq, dtype=torch.long, device=device).unsqueeze(0).expand(batch, -1)
    return {"input_ids": ids, "attention_mask": mask4d, "position_ids": pos_ids}


# ────────────────────────────────────────────────────────────────────────────
# 4. 导出 ONNX

def export_onnx(model, inputs, path: Path, opset: int):
    torch.onnx.export(
        model,
        args=(),
        f=str(path),
        kwargs=inputs,
        opset_version=opset,
        export_params=True,
        do_constant_folding=True,
        input_names=list(inputs.keys()),
        output_names=["logits"],
        training=torch.onnx.TrainingMode.EVAL,
        dynamo=True,
    )


# ────────────────────────────────────────────────────────────────────────────
# 5. CLI

def main():
    parser = argparse.ArgumentParser("Export Qwen3 with RotaryEmbedding")
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--opset", type=int, default=23)
    args = parser.parse_args()

    if args.opset < 23:
        sys.exit("⚠️  RotaryEmbedding 需要 opset≥23")

    if pkg_version.parse(onnx.__version__) < pkg_version.parse("1.20.0"):
        sys.exit(f"⚠️  ONNX {onnx.__version__} 过旧，请升级 onnx>=1.20.0")

    add_local_src_to_syspath()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    model = build_qwen3_model().to(device)
    dummy = build_static_inputs(args.batch, args.seq, device)

    out = Path("demo_output/qwen3_rope23.onnx").resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(model, dummy, out, args.opset)

    m = onnx.load(str(out))
    ops = {n.op_type for n in m.graph.node}
    print("✅ 导出成功，包含 RotaryEmbedding:", "RotaryEmbedding" in ops)


if __name__ == "__main__":
    main()
