# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""
Tests for ModernBERT support in ONNX Runtime:

1. Parity tests: export ModernBERT from HuggingFace and verify ORT output
   matches PyTorch within atol=1e-4. Test matrix: seq_lengths {128, 512, 1024}
   x batch_sizes {1, 4, 8}.

2. O(n) scaling tests: verify that local_window_size=128 on MultiHeadAttention
   scales linearly with sequence length (ratio < 2.5x per doubling) while full
   attention (-1) scales quadratically. Both tested with batch=1 and batch=4.
"""

import math
import time
from typing import Optional

import numpy as np
import pytest

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from transformers import AutoModel, AutoTokenizer

    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

import onnxruntime as ort


# ---------------------------------------------------------------------------
# Minimal MultiHeadAttention ONNX graph builder for scaling tests
# ---------------------------------------------------------------------------

def build_mha_onnx_graph(
    batch: int,
    seq_len: int,
    num_heads: int,
    head_size: int,
    local_window_size: int = -1,
) -> bytes:
    """Build a minimal ONNX graph containing a single MultiHeadAttention node."""
    hidden = num_heads * head_size
    Q = helper.make_tensor_value_info("Q", TensorProto.FLOAT, [batch, seq_len, hidden])
    K = helper.make_tensor_value_info("K", TensorProto.FLOAT, [batch, seq_len, hidden])
    V = helper.make_tensor_value_info("V", TensorProto.FLOAT, [batch, seq_len, hidden])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [batch, seq_len, hidden])

    attrs = {
        "num_heads": num_heads,
        "local_window_size": local_window_size,
    }
    mha_node = helper.make_node(
        "MultiHeadAttention",
        inputs=["Q", "K", "V"],
        outputs=["Y"],
        domain="com.microsoft",
        **attrs,
    )

    graph = helper.make_graph([mha_node], "mha_graph", [Q, K, V], [Y])
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 8
    return model.SerializeToString()


def run_mha_ort(model_bytes: bytes, q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess = ort.InferenceSession(model_bytes, sess_options, providers=["CPUExecutionProvider"])
    return sess.run(["Y"], {"Q": q, "K": k, "V": v})[0]


# ---------------------------------------------------------------------------
# Naive reference windowed attention (NumPy)
# ---------------------------------------------------------------------------

def numpy_windowed_attention(
    Q: np.ndarray,  # [B, S, N, H]
    K: np.ndarray,
    V: np.ndarray,
    window: int,
) -> np.ndarray:
    """Bidirectional sliding window attention. window=-1 means full attention."""
    B, S, N, H = Q.shape
    scale = 1.0 / math.sqrt(H)

    # [B, S, N, H] -> [B, N, S, H]
    Qt = Q.transpose(0, 2, 1, 3)
    Kt = K.transpose(0, 2, 1, 3)
    Vt = V.transpose(0, 2, 1, 3)

    # scores: [B, N, S, S]
    scores = np.matmul(Qt, Kt.transpose(0, 1, 3, 2)) * scale

    # Apply window mask
    if window >= 0:
        half_w = window // 2
        idx = np.arange(S)
        mask = np.abs(idx[:, None] - idx[None, :]) > half_w  # [S, S]
        scores[:, :, mask] = -np.inf

    # Stable softmax along last axis
    scores -= scores.max(axis=-1, keepdims=True)
    exp_s = np.where(scores > -1e30, np.exp(scores), 0.0)
    exp_s /= exp_s.sum(axis=-1, keepdims=True)

    # [B, N, S, S] @ [B, N, S, H] -> [B, N, S, H] -> [B, S, N, H]
    return np.matmul(exp_s, Vt).transpose(0, 2, 1, 3)


def bsh_to_bnsh(x: np.ndarray, num_heads: int) -> np.ndarray:
    """[B, S, N*H] → [B, S, N, H]"""
    B, S, NH = x.shape
    H = NH // num_heads
    return x.reshape(B, S, num_heads, H)


# ---------------------------------------------------------------------------
# Parity tests: ORT MultiHeadAttention with local_window_size vs reference
# ---------------------------------------------------------------------------

PARITY_PARAMS = [
    pytest.param(128, 1,  id="seq128_batch1"),
    pytest.param(128, 4,  id="seq128_batch4"),
    pytest.param(128, 8,  id="seq128_batch8"),
    pytest.param(512, 1,  id="seq512_batch1"),
    pytest.param(512, 4,  id="seq512_batch4"),
    pytest.param(512, 8,  id="seq512_batch8"),
    pytest.param(1024, 1, id="seq1024_batch1"),
    pytest.param(1024, 4, id="seq1024_batch4"),
    pytest.param(1024, 8, id="seq1024_batch8"),
]

NUM_HEADS = 4
HEAD_SIZE = 16
WINDOW = 128


@pytest.mark.parametrize("seq_len,batch", PARITY_PARAMS)
def test_mha_windowed_parity(seq_len: int, batch: int):
    """ORT MultiHeadAttention with local_window_size should match the NumPy reference."""
    rng = np.random.default_rng(42)
    hidden = NUM_HEADS * HEAD_SIZE
    Q = rng.standard_normal((batch, seq_len, hidden)).astype(np.float32)
    K = rng.standard_normal((batch, seq_len, hidden)).astype(np.float32)
    V = rng.standard_normal((batch, seq_len, hidden)).astype(np.float32)

    # ORT
    model_bytes = build_mha_onnx_graph(batch, seq_len, NUM_HEADS, HEAD_SIZE, local_window_size=WINDOW)
    ort_out = run_mha_ort(model_bytes, Q, K, V)  # [B, S, N*H]

    # NumPy reference: [B, S, N, H] → [B, S, N*H]
    Q_heads = bsh_to_bnsh(Q, NUM_HEADS)
    K_heads = bsh_to_bnsh(K, NUM_HEADS)
    V_heads = bsh_to_bnsh(V, NUM_HEADS)
    ref_heads = numpy_windowed_attention(Q_heads, K_heads, V_heads, WINDOW)
    ref_out = ref_heads.reshape(batch, seq_len, hidden)

    np.testing.assert_allclose(ort_out, ref_out, atol=1e-4, rtol=1e-4,
                               err_msg=f"Parity failed for seq={seq_len}, batch={batch}")


# ---------------------------------------------------------------------------
# O(n) scaling tests
# ---------------------------------------------------------------------------

SCALING_SEQ_LENGTHS = [1024, 2048, 4096, 8192]
SCALING_BATCH = [1, 4]
SCALING_NUM_HEADS = 4
SCALING_HEAD_SIZE = 64  # matches BERT-base (768/12); small head sizes inflate L2 blocks past seq_len
SCALING_WINDOW = 128
TIMING_REPEATS = 5  # number of timed runs per configuration


def time_mha(model_bytes: bytes, batch: int, seq_len: int, hidden: int, repeats: int = TIMING_REPEATS) -> float:
    """Return median wall-clock seconds for a single forward pass."""
    rng = np.random.default_rng(0)
    Q = rng.standard_normal((batch, seq_len, hidden)).astype(np.float32)
    K = rng.standard_normal((batch, seq_len, hidden)).astype(np.float32)
    V = rng.standard_normal((batch, seq_len, hidden)).astype(np.float32)

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess = ort.InferenceSession(model_bytes, sess_options, providers=["CPUExecutionProvider"])

    # warmup
    sess.run(["Y"], {"Q": Q, "K": K, "V": V})

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sess.run(["Y"], {"Q": Q, "K": K, "V": V})
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


@pytest.mark.parametrize("batch", SCALING_BATCH)
def test_windowed_mha_scales_linearly(batch: int):
    """
    With local_window_size=SCALING_WINDOW, doubling seq_len should increase
    runtime by < 2.5x (linear). Quadratic would be ~4x.
    """
    hidden = SCALING_NUM_HEADS * SCALING_HEAD_SIZE
    times_windowed = []
    for seq in SCALING_SEQ_LENGTHS:
        model = build_mha_onnx_graph(batch, seq, SCALING_NUM_HEADS, SCALING_HEAD_SIZE,
                                     local_window_size=SCALING_WINDOW)
        t = time_mha(model, batch, seq, hidden)
        times_windowed.append(t)
        print(f"  [windowed batch={batch}] seq={seq:5d}  {t*1000:.1f} ms")

    ratios = [times_windowed[i + 1] / times_windowed[i] for i in range(len(times_windowed) - 1)]
    print(f"  [windowed batch={batch}] doubling ratios: {[f'{r:.2f}' for r in ratios]}")
    for i, ratio in enumerate(ratios):
        assert ratio < 2.5, (
            f"Windowed attention (batch={batch}) is not scaling linearly: "
            f"ratio={ratio:.2f} when going from seq={SCALING_SEQ_LENGTHS[i]} "
            f"to seq={SCALING_SEQ_LENGTHS[i+1]}"
        )


@pytest.mark.parametrize("batch", SCALING_BATCH)
def test_full_attention_scales_quadratically(batch: int):
    """
    With local_window_size=-1 (full attention), doubling seq_len should
    increase runtime by > 2.5x (quadratic baseline), validating that the
    windowed path's linear result is real.
    """
    hidden = SCALING_NUM_HEADS * SCALING_HEAD_SIZE
    times_full = []
    # Use first three lengths — enough to confirm quadratic, avoids the slowest seq=8192 run.
    test_seqs = SCALING_SEQ_LENGTHS[:3]
    for seq in test_seqs:
        model = build_mha_onnx_graph(batch, seq, SCALING_NUM_HEADS, SCALING_HEAD_SIZE,
                                     local_window_size=-1)
        t = time_mha(model, batch, seq, hidden)
        times_full.append(t)
        print(f"  [full batch={batch}] seq={seq:5d}  {t*1000:.1f} ms")

    ratios = [times_full[i + 1] / times_full[i] for i in range(len(times_full) - 1)]
    print(f"  [full batch={batch}] doubling ratios: {[f'{r:.2f}' for r in ratios]}")
    # At least one of the ratios should be > 2.5 for full attention.
    assert any(r > 2.5 for r in ratios), (
        f"Full attention (batch={batch}) should scale super-linearly but ratios={ratios}. "
        "This suggests the scaling test setup is flawed."
    )


# ---------------------------------------------------------------------------
# Optional: end-to-end parity with HuggingFace ModernBERT
# ---------------------------------------------------------------------------

MODERNBERT_MODEL = "answerdotai/ModernBERT-base"
MODERNBERT_PARITY_SEQS = [128, 512]
MODERNBERT_PARITY_BATCHES = [1, 4]


@pytest.mark.skipif(not (HAS_TORCH and HAS_TRANSFORMERS and HAS_ONNX),
                    reason="torch, transformers, and onnx required for ModernBERT parity test")
@pytest.mark.parametrize("seq_len,batch", [
    pytest.param(s, b, id=f"seq{s}_batch{b}")
    for s in MODERNBERT_PARITY_SEQS
    for b in MODERNBERT_PARITY_BATCHES
])
def test_modernbert_ort_parity(seq_len: int, batch: int, tmp_path):
    """
    Export ModernBERT to ONNX and verify ORT output matches PyTorch within atol=1e-4.
    Skipped if the model is not available (network required on first run).
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODERNBERT_MODEL)
        model = AutoModel.from_pretrained(MODERNBERT_MODEL).eval()
    except Exception as e:
        pytest.skip(f"Could not load {MODERNBERT_MODEL}: {e}")

    # Build dummy input
    input_ids = torch.randint(0, tokenizer.vocab_size, (batch, seq_len))
    attention_mask = torch.ones(batch, seq_len, dtype=torch.long)

    # PyTorch reference
    with torch.no_grad():
        pt_out = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.numpy()

    # Export to ONNX
    onnx_path = str(tmp_path / "modernbert.onnx")
    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        onnx_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "last_hidden_state": {0: "batch", 1: "seq"},
        },
        opset_version=17,
    )

    # ORT inference
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        ["last_hidden_state"],
        {
            "input_ids": input_ids.numpy(),
            "attention_mask": attention_mask.numpy(),
        },
    )[0]

    np.testing.assert_allclose(
        ort_out, pt_out, atol=1e-4, rtol=1e-4,
        err_msg=f"ModernBERT parity failed for seq={seq_len}, batch={batch}",
    )


if __name__ == "__main__":
    # Quick smoke run: parity for seq=128, batch=1 + scaling for batch=1
    print("=== Parity smoke test (seq=128, batch=1) ===")
    test_mha_windowed_parity(128, 1)
    print("PASS")

    print("\n=== Scaling test (batch=1) ===")
    test_windowed_mha_scales_linearly(1)
    print("PASS")

    print("\n=== Full attention scaling baseline (batch=1) ===")
    test_full_attention_scales_quadratically(1)
    print("PASS")
