# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""
Convert ModernBERT (answerdotai/ModernBERT-base or -large) from HuggingFace
to an optimized ONNX model that uses the MultiHeadAttention op with
local_window_size set on alternating local attention layers.

Usage:
    python convert_to_onnx.py --model ModernBERT-base --output modernbert_base.onnx
    python convert_to_onnx.py --model ModernBERT-large --output modernbert_large.onnx --seq_len 4096

Requirements:
    pip install torch transformers onnx onnxruntime
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def _check_deps():
    missing = []
    for pkg in ("torch", "transformers", "onnx", "onnxruntime"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        raise ImportError(f"Missing required packages: {', '.join(missing)}. "
                          f"Run: pip install {' '.join(missing)}")


def export_to_onnx(
    model_name_or_path: str,
    onnx_path: str,
    seq_len: int = 512,
    batch_size: int = 1,
    opset: int = 17,
) -> None:
    """Export a HuggingFace ModernBERT model to ONNX."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    logger.info("Loading model %s ...", model_name_or_path)
    model = AutoModel.from_pretrained(model_name_or_path).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    dummy_input_ids = torch.randint(1, tokenizer.vocab_size, (batch_size, seq_len))
    dummy_attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

    logger.info("Exporting to ONNX (seq_len=%d, batch_size=%d) ...", seq_len, batch_size)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_input_ids, dummy_attention_mask),
            onnx_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "last_hidden_state": {0: "batch", 1: "seq"},
            },
            opset_version=opset,
            do_constant_folding=True,
        )
    logger.info("ONNX model saved to %s", onnx_path)


def optimize_model(
    onnx_path: str,
    optimized_path: str,
    local_window_size: int = 128,
    local_attention_layers: list | None = None,
) -> None:
    """
    Run ORT graph optimizations and set local_window_size on the fused
    MultiHeadAttention nodes for ModernBERT's alternating local attention layers.

    ModernBERT alternates global (even layers) and local (odd layers) attention.
    After the BertOnnxModel optimizer fuses attention patterns into MultiHeadAttention
    nodes, this function patches the odd-layer nodes to add local_window_size.
    """
    import onnx
    from onnx import TensorProto, numpy_helper

    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    try:
        from optimizer import optimize_model as ort_optimize
    except ImportError:
        logger.warning("onnxruntime optimizer not available; skipping graph optimization.")
        ort_optimize = None

    if ort_optimize is not None:
        logger.info("Running ORT graph optimization ...")
        opt_model = ort_optimize(
            onnx_path,
            model_type="bert",
            num_heads=0,   # auto-detect
            hidden_size=0,  # auto-detect
            optimization_options=None,
        )
        opt_model.save_model_to_file(optimized_path)
        model = onnx.load(optimized_path)
    else:
        model = onnx.load(onnx_path)

    # Patch MultiHeadAttention nodes for local layers.
    if local_attention_layers is None:
        # Default ModernBERT pattern: odd-indexed layers are local.
        # We detect them by counting MHA nodes in graph order and patching odd ones.
        local_attention_layers_set = None  # patch every other MHA
    else:
        local_attention_layers_set = set(local_attention_layers)

    mha_count = 0
    patched = 0
    for node in model.graph.node:
        if node.op_type == "MultiHeadAttention" and node.domain == "com.microsoft":
            is_local = (
                mha_count in local_attention_layers_set
                if local_attention_layers_set is not None
                else (mha_count % 2 == 1)
            )
            if is_local:
                # Remove existing local_window_size attr if present, then add correct value.
                for attr in list(node.attribute):
                    if attr.name == "local_window_size":
                        node.attribute.remove(attr)
                        break
                new_attr = onnx.helper.make_attribute("local_window_size", local_window_size)
                node.attribute.append(new_attr)
                patched += 1
            mha_count += 1

    logger.info("Patched %d/%d MultiHeadAttention nodes with local_window_size=%d",
                patched, mha_count, local_window_size)

    onnx.save(model, optimized_path)
    logger.info("Optimized model saved to %s", optimized_path)


def verify_parity(
    pt_model_name: str,
    onnx_path: str,
    seq_len: int = 128,
    batch_size: int = 1,
    atol: float = 1e-4,
) -> None:
    """Run a parity check: compare ORT output vs PyTorch reference."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    import onnxruntime as ort

    logger.info("Verifying parity (seq_len=%d, batch_size=%d, atol=%g) ...", seq_len, batch_size, atol)
    tokenizer = AutoTokenizer.from_pretrained(pt_model_name)
    model = AutoModel.from_pretrained(pt_model_name).eval()

    input_ids = torch.randint(1, tokenizer.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

    with torch.no_grad():
        pt_out = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.numpy()

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        ["last_hidden_state"],
        {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()},
    )[0]

    max_diff = np.max(np.abs(ort_out - pt_out))
    if max_diff > atol:
        raise ValueError(f"Parity check FAILED: max_diff={max_diff:.6f} > atol={atol}")
    logger.info("Parity check PASSED: max_diff=%.6f", max_diff)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from modernbert_helper import PRETRAINED_MODERNBERT_MODELS, MODERNBERT_BASE_CONFIG

    parser = argparse.ArgumentParser(
        description="Convert ModernBERT to optimized ONNX with sliding window flash attention."
    )
    parser.add_argument(
        "--model",
        default="ModernBERT-base",
        choices=list(PRETRAINED_MODERNBERT_MODELS.keys()),
        help="Model variant to convert",
    )
    parser.add_argument("--output", default=None, help="Output ONNX path (default: <model>.onnx)")
    parser.add_argument("--seq_len", type=int, default=512, help="Sequence length for export")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for export")
    parser.add_argument("--window", type=int, default=128, help="Local attention window size")
    parser.add_argument("--no_optimize", action="store_true", help="Skip graph optimization")
    parser.add_argument("--verify", action="store_true", help="Run parity verification after export")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmarks after export")
    parser.add_argument(
        "--benchmark_seq_lens",
        nargs="+",
        type=int,
        default=[512, 1024, 2048, 4096],
        help="Sequence lengths for benchmarking",
    )
    args = parser.parse_args()

    _check_deps()

    model_id = PRETRAINED_MODERNBERT_MODELS[args.model]
    output_path = args.output or f"{args.model.lower().replace('-', '_')}.onnx"
    opt_path = output_path.replace(".onnx", "_optimized.onnx")

    # Step 1: Export base ONNX
    export_to_onnx(model_id, output_path, seq_len=args.seq_len, batch_size=args.batch_size)

    # Step 2: Optimize and patch local attention layers
    if not args.no_optimize:
        optimize_model(output_path, opt_path, local_window_size=args.window)
        final_path = opt_path
    else:
        final_path = output_path

    # Step 3: Parity check
    if args.verify:
        verify_parity(model_id, final_path, seq_len=min(args.seq_len, 512), batch_size=1)

    # Step 4: Benchmarks
    if args.benchmark:
        import onnxruntime as ort
        from modernbert_helper import ModernBertHelper

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess = ort.InferenceSession(final_path, sess_opts, providers=["CPUExecutionProvider"])

        print(f"\nBenchmark results for {args.model} (window={args.window}):")
        print(f"{'batch':>6} {'seq':>6} {'median_ms':>12} {'mean_ms':>10} {'p95_ms':>10}")
        print("-" * 50)
        for seq in args.benchmark_seq_lens:
            for batch in [1, 4]:
                stats = ModernBertHelper.benchmark(sess, batch, seq)
                print(f"{batch:>6} {seq:>6} {stats['median_ms']:>12.1f} "
                      f"{stats['mean_ms']:>10.1f} {stats['p95_ms']:>10.1f}")


if __name__ == "__main__":
    main()
