# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""
Optimization pipeline for exported ModernBERT ONNX models.

apply_optimizations(input_path, output_path, config) runs:
  1. FusionSdpaToMha  — fuses every SDPA subgraph into MultiHeadAttention
                        (anchored on Softmax; handles RoPE upstream of Q/K)
  2. prune_graph      — removes orphaned nodes left after fusion

Usage:
    python optimize_modernbert.py input.onnx output.onnx
"""

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import onnx

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from onnx_model import OnnxModel

from fusion_sdpa_attention import FusionSdpaToMha

logger = logging.getLogger(__name__)


@dataclass
class ModernBertConfig:
    num_heads: int = 12
    local_window_size: int = 128     # ModernBERT-base default
    # ModernBERT-large: num_heads=16, hidden=1024, same window


MODERNBERT_BASE  = ModernBertConfig(num_heads=12, local_window_size=128)
MODERNBERT_LARGE = ModernBertConfig(num_heads=16, local_window_size=128)


def apply_optimizations(
    input_path: str,
    output_path: str,
    config: ModernBertConfig = MODERNBERT_BASE,
) -> int:
    """
    Apply the SDPA→MHA fusion pass to a ModernBERT ONNX model.

    Returns the number of MultiHeadAttention nodes fused.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logger.info("Loading %s ...", input_path)
    model_proto = onnx.load(input_path)
    model = OnnxModel(model_proto)

    fusion = FusionSdpaToMha(model, config.num_heads, config.local_window_size)
    fusion.apply()

    fused = sum(1 for n in model.model.graph.node if n.op_type == "MultiHeadAttention")
    logger.info("MultiHeadAttention nodes after fusion: %d", fused)

    model.prune_graph()
    model.save_model_to_file(output_path)
    logger.info("Saved optimized model to %s", output_path)
    return fused


def detect_config(model_proto: onnx.ModelProto) -> ModernBertConfig:
    """Infer num_heads from the QK MatMul output shape."""
    for vi in model_proto.graph.value_info:
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if len(dims) == 4 and dims[1] in (12, 16) and dims[3] == 64:
            num_heads = dims[1]
            return ModernBertConfig(num_heads=num_heads)
    return MODERNBERT_BASE


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Optimize ModernBERT ONNX model.")
    parser.add_argument("input",  help="Input ONNX path")
    parser.add_argument("output", help="Output ONNX path")
    parser.add_argument("--large", action="store_true", help="Use ModernBERT-large config")
    parser.add_argument("--window", type=int, default=128, help="Local attention window size")
    args = parser.parse_args()

    cfg = MODERNBERT_LARGE if args.large else MODERNBERT_BASE
    cfg.local_window_size = args.window
    apply_optimizations(args.input, args.output, cfg)
