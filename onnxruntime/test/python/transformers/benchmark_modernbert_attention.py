"""
Benchmark ModernBERT-base attention: three configurations compared side-by-side.

1. ORT windowed flash  — synthetic 22-layer attention graph using our fused
                         MultiHeadAttention op with local_window_size=128.
                         Attention only, no projection weights.

2. PyTorch SDPA        — same synthetic attention stack via torch SDPA loop.
                         Attention only, no projection weights.

3. Transformers full   — full ModernBERT-base forward pass via HuggingFace
                         (embeddings + 22 × QKV proj + attn + out proj + GeGLU FFN + norms).
                         Requires network access on first run to download weights.

Configs 1 and 2 isolate the attention kernel.
Config 3 is what you'd actually run in production and puts configs 1-2 in context.

Usage:
    PYTHONPATH=/path/to/ort/build python3 benchmark_modernbert_attention.py
    PYTHONPATH=/path/to/ort/build python3 benchmark_modernbert_attention.py --batch 4
    PYTHONPATH=/path/to/ort/build python3 benchmark_modernbert_attention.py --no_transformers
"""

import argparse
import logging
import time
import torch

import numpy as np
import torch
import torch.nn.functional as F

logging.disable(logging.CRITICAL)

MODEL_ID = "answerdotai/ModernBERT-large"
NUM_HEADS = 12
HEAD_SIZE = 64
HIDDEN = NUM_HEADS * HEAD_SIZE   # 768
NUM_LAYERS = 22
GLOBAL_EVERY_N = 3               # layer i is global if i % 3 == 0
LOCAL_WINDOW = 128
DEFAULT_SEQ_LENS = [128, 256, 512, 1024, 2048, 4096]
WARMUP = 3
REPEATS = 7

torch.nn.attention.WARN_FOR_UNFUSED_KERNELS = True
def is_global(layer_idx: int) -> bool:
    return (layer_idx % GLOBAL_EVERY_N) == 0


# ---------------------------------------------------------------------------
# ORT: 22 fused MultiHeadAttention nodes (attention only)
# ---------------------------------------------------------------------------

def build_ort_graph(batch: int, seq: int) -> bytes:
    from onnx import helper, TensorProto

    nodes = [
        helper.make_node(
            "MultiHeadAttention",
            inputs=[f"x{i}"] * 3,
            outputs=[f"x{i+1}"],
            domain="com.microsoft",
            num_heads=NUM_HEADS,
            local_window_size=-1 if is_global(i) else LOCAL_WINDOW,
        )
        for i in range(NUM_LAYERS)
    ]
    graph = helper.make_graph(
        nodes, "modernbert_attn",
        [helper.make_tensor_value_info("x0", TensorProto.FLOAT, [batch, seq, HIDDEN])],
        [helper.make_tensor_value_info(f"x{NUM_LAYERS}", TensorProto.FLOAT, [batch, seq, HIDDEN])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 8
    return model.SerializeToString()


def measure_ort(sess, x_np: np.ndarray, warmup: int, repeats: int) -> float:
    feed = {"x0": x_np}
    for _ in range(warmup):
        sess.run(None, feed)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sess.run(None, feed)
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


# ---------------------------------------------------------------------------
# PyTorch SDPA: 22-layer loop (attention only)
# ---------------------------------------------------------------------------

def make_local_mask(seq: int) -> torch.Tensor:
    """Additive mask: 0 for in-window, -inf for out-of-window."""
    idx = torch.arange(seq)
    oow = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() > LOCAL_WINDOW // 2
    return oow.float().masked_fill(oow, float("-inf")).unsqueeze(0).unsqueeze(0)


def run_pt_sdpa(x: torch.Tensor, local_mask: torch.Tensor) -> torch.Tensor:
    B, S, _ = x.shape
    h = x.reshape(B, S, NUM_HEADS, HEAD_SIZE).transpose(1, 2)
    for i in range(NUM_LAYERS):
        h = F.scaled_dot_product_attention(h, h, h,
                                           attn_mask=None if is_global(i) else local_mask)
    return h.transpose(1, 2).reshape(B, S, HIDDEN)


def measure_pt_sdpa(x: torch.Tensor, local_mask: torch.Tensor,
                    warmup: int, repeats: int) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            run_pt_sdpa(x, local_mask)
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            run_pt_sdpa(x, local_mask)
            ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


# ---------------------------------------------------------------------------
# Transformers: full ModernBERT-base forward pass
# ---------------------------------------------------------------------------

def load_transformers_model():
    from transformers import AutoModel, AutoTokenizer
    import os
    os.environ["OMP_NUM_THREADS"] = str(os.cpu_count())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, attn_implementation="paged|sdpa").eval()
    #model = torch.compile(model,backend="inductor", mode="max-autotune")
    import torch._inductor.config
    torch.backends.mkldnn.enabled = True
    torch.backends.mkldnn.allow_tf32 = True

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch._inductor.config.freezing = True
    model = torch.compile(model, backend="inductor")
    return model, tokenizer


def measure_transformers(model, tokenizer, batch: int, seq: int,
                         warmup: int, repeats: int) -> float:
    ids = torch.randint(1, tokenizer.vocab_size, (batch, seq))
    mask = torch.ones(batch, seq, dtype=torch.long)
    with torch.no_grad():
        for _ in range(warmup):
            model(input_ids=ids, attention_mask=mask)
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(input_ids=ids, attention_mask=mask)
            ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compare ORT windowed flash, PyTorch SDPA, and full "
                    "Transformers ModernBERT-base forward pass."
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1,
                        help="ORT intra_op_num_threads")
    parser.add_argument("--seq_lens", nargs="+", type=int, default=DEFAULT_SEQ_LENS)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--no_transformers", action="store_true",
                        help="Skip the full Transformers forward pass (no network needed)")
    args = parser.parse_args()

    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads

    # Load Transformers model once upfront
    tf_model = tf_tokenizer = None
    if not args.no_transformers:
        try:
            print(f"Loading {MODEL_ID} from HuggingFace ...")
            tf_model, tf_tokenizer = load_transformers_model()
            print("Loaded.\n")
        except Exception as e:
            print(f"Could not load Transformers model ({e}); skipping.\n")

    print(f"ModernBERT-base  |  {NUM_LAYERS} layers, hidden={HIDDEN}, "
          f"heads={NUM_HEADS}, window={LOCAL_WINDOW}")
    print(f"batch={args.batch}, ORT threads={args.threads}, "
          f"median of {args.repeats} runs")
    print()
    print(f"{'':55}  attn-only cols show attention kernel in isolation.")
    print(f"{'':55}  'full model' includes embeddings, projections, FFN, norms.")
    print()

    hdr = (f"{'seq':>6}  {'ORT+flash':>10}  {'PT SDPA':>9}"
           + (f"  {'full model':>11}  {'attn%':>6}"  ""))
    print(hdr)
    print("-" * len(hdr))

    for seq in args.seq_lens:
        x_np = np.random.randn(args.batch, seq, HIDDEN).astype(np.float32)
        x_t = torch.from_numpy(x_np)
        local_mask = make_local_mask(seq)

        sess = ort.InferenceSession(
            build_ort_graph(args.batch, seq), opts,
            providers=["CPUExecutionProvider"],
        )
        ort_ms = measure_ort(sess, x_np, args.warmup, args.repeats)
        pt_ms = measure_pt_sdpa(x_t, local_mask, args.warmup, args.repeats)

        row = f"{seq:>6}  {ort_ms:>10.1f}  {pt_ms:>9.1f}"

        if tf_model is not None:
            full_ms = measure_transformers(
                tf_model, tf_tokenizer, args.batch, seq, args.warmup, args.repeats)
            # attn% = ORT attn time as fraction of full model time
            attn_pct = ort_ms / full_ms * 100
            row += f"  {full_ms:>11.1f}  {attn_pct:>5.1f}%"

        print(row)

    print()
    print("ORT+flash : fused MultiHeadAttention with local_window_size — attention only")
    print("PT SDPA   : torch.nn.functional.scaled_dot_product_attention loop — attention only")
    print("full model: HuggingFace transformers eager forward pass — complete model")
    print("attn%     : ORT attention time as % of full model (how much attention dominates)")


if __name__ == "__main__":
    main()
