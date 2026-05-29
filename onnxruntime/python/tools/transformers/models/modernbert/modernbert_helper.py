# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Helper utilities for ModernBERT model input generation and benchmarking."""

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

PRETRAINED_MODERNBERT_MODELS = {
    "ModernBERT-base": "answerdotai/ModernBERT-base",
    "ModernBERT-large": "answerdotai/ModernBERT-large",
}

# ModernBERT-base defaults
MODERNBERT_BASE_CONFIG = {
    "hidden_size": 768,
    "num_hidden_layers": 22,
    "num_attention_heads": 12,
    "intermediate_size": 1152,
    "local_attention_window": 128,
    # Layers with local attention (0-indexed). ModernBERT alternates: even=global, odd=local.
    "local_attention_layers": list(range(1, 22, 2)),
}

MODERNBERT_LARGE_CONFIG = {
    "hidden_size": 1024,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "intermediate_size": 1536,
    "local_attention_window": 128,
    "local_attention_layers": list(range(1, 28, 2)),
}


@dataclass
class ModernBertInputs:
    input_ids: np.ndarray      # [batch, seq_len] int64
    attention_mask: np.ndarray  # [batch, seq_len] int64

    def get_ort_inputs(self) -> dict:
        return {
            "input_ids": np.ascontiguousarray(self.input_ids),
            "attention_mask": np.ascontiguousarray(self.attention_mask),
        }


class ModernBertHelper:
    """Helper for ModernBERT model conversion, inference, and benchmarking."""

    @staticmethod
    def get_dummy_inputs(
        batch_size: int,
        sequence_length: int,
        vocab_size: int = 50368,  # ModernBERT uses a 50368-token vocab
        seed: int = 0,
    ) -> ModernBertInputs:
        """Generate random dummy inputs for ModernBERT."""
        rng = np.random.default_rng(seed)
        input_ids = rng.integers(1, vocab_size, size=(batch_size, sequence_length), dtype=np.int64)
        attention_mask = np.ones((batch_size, sequence_length), dtype=np.int64)
        return ModernBertInputs(input_ids=input_ids, attention_mask=attention_mask)

    @staticmethod
    def benchmark(
        ort_session,
        batch_size: int,
        sequence_length: int,
        num_runs: int = 10,
        warmup_runs: int = 3,
        vocab_size: int = 50368,
    ) -> dict:
        """Run inference benchmark and return timing statistics (in ms)."""
        inputs = ModernBertHelper.get_dummy_inputs(batch_size, sequence_length, vocab_size=vocab_size)
        ort_inputs = inputs.get_ort_inputs()

        # Warmup
        for _ in range(warmup_runs):
            ort_session.run(None, ort_inputs)

        times = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            ort_session.run(None, ort_inputs)
            times.append((time.perf_counter() - t0) * 1000.0)

        return {
            "batch_size": batch_size,
            "sequence_length": sequence_length,
            "mean_ms": float(np.mean(times)),
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "min_ms": float(np.min(times)),
        }
