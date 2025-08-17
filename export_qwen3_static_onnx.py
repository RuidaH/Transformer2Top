#!/usr/bin/env python3


import argparse
import json
import os
import sys
from pathlib import Path

import torch
import onnx


def add_local_src_to_syspath() -> None:
    # 确保可以从本仓库的 src 目录导入 transformers（未安装到环境时）
    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))


def build_qwen3_model(hidden_size: int,
                      intermediate_size: int,
                      num_attention_heads: int,
                      num_kv_heads: int,
                      head_dim: int,
                      num_hidden_layers: int,
                      max_position_embeddings: int,
                      rope_theta: float,
                      torch_dtype: str = "float32",
                      tie_word_embeddings: bool = True):
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if torch_dtype not in dtype_map:
        raise ValueError(f"Unsupported torch_dtype: {torch_dtype}")

    config = Qwen3Config(
        vocab_size=151936,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        hidden_act="silu",
        max_position_embeddings=max_position_embeddings,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=False,                 # 关闭 cache，避免导出 past_key_values
        tie_word_embeddings=tie_word_embeddings,
        rope_theta=rope_theta,
        rope_scaling=None,
        attention_bias=False,
        use_sliding_window=False,
        attention_dropout=0.0,           # 关闭 dropout
    )

    # dtype 只影响参数默认推理精度；导出时我们使用 torch.onnx.export 的输入 dtype 为准
    model = Qwen3ForCausalLM(config).to(dtype_map[torch_dtype])
    # 强制使用 eager 注意力与掩码实现，避免导出时走 SDPA/vmap 路径
    try:
        model.config.attn_implementation = "eager"
        setattr(model.config, "_attn_implementation", "eager")
    except Exception:
        pass
    model.eval()
    torch.set_grad_enabled(False)
    return model, config


def build_static_inputs(batch_size: int, seq_len: int, device: torch.device):
    # 固定形状输入（占位）
    input_ids = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    # 预先构造 4D 浮点掩码，直接绕过内部 vmap 掩码构造
    # 形状：(B, 1, L, L)，eager 路径需要 0（可见）/-inf（不可见）
    lower_bool = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    lower_bool = lower_bool.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, seq_len, seq_len)
    zero = torch.tensor(0.0, device=device, dtype=torch.float32)
    neg_inf = torch.tensor(float("-inf"), device=device, dtype=torch.float32)
    attention_mask_4d = torch.where(lower_bool, zero, neg_inf)

    # position_ids：按 0..seq_len-1，并在 batch 维复制
    position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask_4d,
        "position_ids": position_ids,
    }


def export_onnx(model, inputs: dict, output_path: Path, opset: int, do_constant_folding: bool, dynamo: bool) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dynamic_axes = None  # 完全静态：固定 batch、seq_len（便于后续子图融合）

    print(model)

    # ONNX 导出
    torch.onnx.export(
        model=model,
        args=(),
        f=str(output_path),
        kwargs=inputs,
        export_params=True,
        opset_version=opset,
        do_constant_folding=do_constant_folding,
        input_names=list(inputs.keys()),
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        training=torch.onnx.TrainingMode.EVAL,
        dynamo=True  # 启用新的 ONNX 导出器
    )

def parse_args():
    parser = argparse.ArgumentParser(description="Export Qwen3 static ONNX (1-layer, fixed seq_len)")

    # 近似 Qwen3-0.6B 的默认参数（可按需调整）
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--intermediate-size", type=int, default=3072)
    parser.add_argument("--num-attention-heads", type=int, default=16)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--num-hidden-layers", type=int, default=1)
    parser.add_argument("--max-position-embeddings", type=int, default=40960)
    parser.add_argument("--rope-theta", type=float, default=1_000_000.0)
    parser.add_argument("--torch-dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"]) 

    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=128)

    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-constant-folding", action="store_true")

    parser.add_argument("--output", type=str, default=None,
                        help="输出 ONNX 路径。若未提供，将写入 demo_output/static_export/qwen3_0p6b_1L_seq{seq}.onnx")

    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU 导出")
    parser.add_argument("--no-local-src", action="store_true", help="不自动将本仓库 src 加入 sys.path")

    return parser.parse_args()


def main():
    args = parse_args()

    if not args.no_local_src:
        add_local_src_to_syspath()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    model, config = build_qwen3_model(
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_attention_heads=args.num_attention_heads,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        num_hidden_layers=args.num_hidden_layers,
        max_position_embeddings=args.max_position_embeddings,
        rope_theta=args.rope_theta,
        torch_dtype=args.torch_dtype,
        tie_word_embeddings=True,
    )

    model.to(device)

    inputs = build_static_inputs(batch_size=args.batch_size, seq_len=args.seq_len, device=device)

    if args.output is None:
        out_dir = Path(__file__).resolve().parents[1] / "demo_output" / "static_export"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / f"qwen3_0p6b_{config.num_hidden_layers}L_seq{args.seq_len}.onnx"
    else:
        output_path = Path(args.output)

    export_onnx(
        model=model,
        inputs=inputs,
        output_path=output_path,
        opset=args.opset,
        do_constant_folding=(not args.no_constant_folding),
        dynamo=True
    )

    onnx_model = onnx.load(str(output_path))

    # 2. 打印模型用到的所有 op_type（去重后）
    ops = {n.op_type for n in onnx_model.graph.node}
    print("ops:", ops)


if __name__ == "__main__":
    main()


