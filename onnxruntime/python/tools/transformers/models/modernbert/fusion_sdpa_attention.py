# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""
Softmax-anchored SDPA → MultiHeadAttention fusion for ModernBERT.

Anchors on every Softmax node, traces backward through:
    MatMul(Q_bnsh, K_bnsh^T) → Mul(scale) → Add(mask) → Softmax
and forward through:
    Softmax → MatMul(scores, V_bnsh) → Transpose → Reshape(BSH)

Replaces the whole subgraph with a single MultiHeadAttention node.
local_window_size is set to the configured window size for local layers
(those whose mask contains a LessOrEqual(Abs(Sub())) sliding-window term)
and to -1 for global layers (attention-mask only).

Limitation: the padding attention_mask is dropped from the fused node,
which keeps the flash attention path active.  For batches with variable-
length sequences padded to the same length, output on pad tokens will
differ from PyTorch; CLS-only classifiers are unaffected.
"""

import logging
import sys
from pathlib import Path

import numpy as np
from onnx import NodeProto, TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from fusion_base import Fusion
from onnx_model import OnnxModel

logger = logging.getLogger(__name__)


class FusionSdpaToMha(Fusion):
    """Fuse decomposed SDPA subgraph into com.microsoft::MultiHeadAttention."""

    def __init__(self, model: OnnxModel, num_heads: int, local_window_size: int = 128):
        super().__init__(model, "MultiHeadAttention", "Softmax")
        self.num_heads = num_heads
        self.local_window_size = local_window_size

    # ------------------------------------------------------------------
    # Public entry point (called per Softmax node by Fusion.apply())
    # ------------------------------------------------------------------

    def fuse(self, softmax_node: NodeProto, input_name_to_nodes, output_name_to_node):
        result = self._try_fuse(softmax_node, input_name_to_nodes, output_name_to_node)
        if result:
            logger.debug("Fused SDPA at Softmax %s (local_window_size=%d)",
                         softmax_node.name, result)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parent(self, node: NodeProto, input_idx: int,
                output_name_to_node: dict, expected_op: str | None = None):
        """Return the single node producing node.input[input_idx], or None."""
        if input_idx >= len(node.input):
            return None
        name = node.input[input_idx]
        parent = output_name_to_node.get(name)
        if parent is None:
            return None
        if expected_op and parent.op_type != expected_op:
            return None
        return parent

    def _single_child(self, node: NodeProto, input_name_to_nodes: dict,
                      expected_op: str | None = None):
        """Return the unique consumer of node.output[0], or None."""
        consumers = input_name_to_nodes.get(node.output[0], [])
        if len(consumers) != 1:
            return None
        child = consumers[0]
        if expected_op and child.op_type != expected_op:
            return None
        return child

    def _has_op_in_subgraph(self, name: str, op_type: str,
                             output_name_to_node: dict,
                             visited: set, max_depth: int = 10) -> bool:
        """DFS: return True if op_type is reachable from name within max_depth."""
        if max_depth <= 0 or name in visited:
            return False
        visited.add(name)
        node = output_name_to_node.get(name)
        if node is None:
            return False
        if node.op_type == op_type:
            return True
        return any(
            self._has_op_in_subgraph(inp, op_type, output_name_to_node, visited, max_depth - 1)
            for inp in node.input
        )

    def _is_local_mask(self, mask_name: str, output_name_to_node: dict) -> bool:
        """
        Local layers add a LessOrEqual(Abs(Sub(q,k)), half_window) term to the mask.
        Global layers only have the padding-based attention mask.
        """
        return self._has_op_in_subgraph(
            mask_name, "LessOrEqual", output_name_to_node, set()
        )

    def _make_unique(self, prefix: str) -> str:
        return self.model.create_node_name(prefix)

    def _insert_bnsh_to_bsh(self, bnsh_name: str, shape_tensor_name: str,
                             nodes_to_add: list) -> str:
        """
        Insert Transpose([0,2,1,3]) + Reshape(shape_tensor) to convert
        BNSH [B,N,S,H] → BSNH [B,S,N,H] → BSH [B,S,N*H].
        Returns the name of the final BSH tensor.
        """
        bsnh_name = self._make_unique("bsnh")
        bsh_name  = self._make_unique("bsh")

        transpose_node = helper.make_node(
            "Transpose",
            inputs=[bnsh_name],
            outputs=[bsnh_name],
            name=self._make_unique("Transpose_bnsh_to_bsnh"),
            perm=[0, 2, 1, 3],
        )
        reshape_node = helper.make_node(
            "Reshape",
            inputs=[bsnh_name, shape_tensor_name],
            outputs=[bsh_name],
            name=self._make_unique("Reshape_bsnh_to_bsh"),
            allowzero=1,
        )
        nodes_to_add.extend([transpose_node, reshape_node])
        return bsh_name

    def _insert_bsnh_to_bsh(self, bsnh_name: str, shape_tensor_name: str,
                              nodes_to_add: list) -> str:
        """
        Insert Reshape(shape_tensor) to convert BSNH [B,S,N,H] → BSH [B,S,N*H].
        Returns the name of the BSH tensor.
        """
        bsh_name = self._make_unique("bsh")
        reshape_node = helper.make_node(
            "Reshape",
            inputs=[bsnh_name, shape_tensor_name],
            outputs=[bsh_name],
            name=self._make_unique("Reshape_bsnh_to_bsh"),
            allowzero=1,
        )
        nodes_to_add.append(reshape_node)
        return bsh_name

    # ------------------------------------------------------------------
    # Core fusion logic
    # ------------------------------------------------------------------

    def _try_fuse(self, softmax_node: NodeProto,
                  input_name_to_nodes: dict,
                  output_name_to_node: dict) -> int | None:
        """
        Attempt to fuse this Softmax node's SDPA pattern.
        Returns local_window_size used (int) on success, None on failure.
        """

        # ── 1. Backward: Softmax ← Add(scale_mul, mask) ────────────────
        add_node = self._parent(softmax_node, 0, output_name_to_node, "Add")
        if add_node is None:
            return None

        # scale_mul can be input[0] or input[1] of the Add node
        scale_mul = self._parent(add_node, 0, output_name_to_node, "Mul")
        mask_input_idx = 1
        if scale_mul is None:
            scale_mul = self._parent(add_node, 1, output_name_to_node, "Mul")
            mask_input_idx = 0
        if scale_mul is None:
            return None

        mask_name = add_node.input[mask_input_idx]

        # ── 2. Backward: Mul(QK, scale) ← MatMul(Q_bnsh, K_T) ─────────
        # QK result is scale_mul input that comes from a MatMul
        qk_matmul = self._parent(scale_mul, 0, output_name_to_node, "MatMul")
        if qk_matmul is None:
            qk_matmul = self._parent(scale_mul, 1, output_name_to_node, "MatMul")
        if qk_matmul is None:
            return None

        Q_bnsh_name = qk_matmul.input[0]

        # K^T is input[1] of QK MatMul; must come from a Transpose
        K_T_node = self._parent(qk_matmul, 1, output_name_to_node, "Transpose")
        if K_T_node is None:
            return None
        K_bnsh_name = K_T_node.input[0]

        # ── 3. Forward: Softmax → MatMul(scores, V_T) ──────────────────
        sv_matmul = self._single_child(softmax_node, input_name_to_nodes, "MatMul")
        if sv_matmul is None:
            return None

        # V is input[1] of scores-V MatMul, expected after a Transpose
        V_T_node = self._parent(sv_matmul, 1, output_name_to_node, "Transpose")
        if V_T_node is None:
            return None
        V_bsnh_name = V_T_node.input[0]   # V in BSNH [B,S,N,H]

        # ── 4. Forward: scores@V → Transpose([0,2,1,3]) → Reshape(BSH) ─
        post_transpose = self._single_child(sv_matmul, input_name_to_nodes, "Transpose")
        if post_transpose is None:
            return None
        # Verify perm is [0,2,1,3] (BNSH→BSNH)
        perm = list(post_transpose.attribute[0].ints)
        if perm != [0, 2, 1, 3]:
            return None

        post_reshape = self._single_child(post_transpose, input_name_to_nodes, "Reshape")
        if post_reshape is None:
            return None

        # The shape tensor used by post_reshape — reuse it for Q/K/V reshapes
        shape_tensor_name = post_reshape.input[1]
        mha_output_name   = post_reshape.output[0]

        # ── 5. Detect local vs global ────────────────────────────────────
        is_local = self._is_local_mask(mask_name, output_name_to_node)
        window_size = self.local_window_size if is_local else -1

        # ── 6. Build BSH inputs ──────────────────────────────────────────
        new_nodes: list[NodeProto] = []
        Q_bsh = self._insert_bnsh_to_bsh(Q_bnsh_name, shape_tensor_name, new_nodes)
        K_bsh = self._insert_bnsh_to_bsh(K_bnsh_name, shape_tensor_name, new_nodes)
        V_bsh = self._insert_bsnh_to_bsh(V_bsnh_name, shape_tensor_name, new_nodes)

        # ── 7. Create MultiHeadAttention node ────────────────────────────
        mha_node = helper.make_node(
            "MultiHeadAttention",
            inputs=[Q_bsh, K_bsh, V_bsh],
            outputs=[mha_output_name],
            name=self._make_unique("MultiHeadAttention"),
            domain="com.microsoft",
            num_heads=self.num_heads,
            local_window_size=window_size,
        )
        new_nodes.append(mha_node)

        # ── 8. Commit ────────────────────────────────────────────────────
        self.nodes_to_add.extend(new_nodes)
        self.node_name_to_graph_name.update(
            {n.name: self.this_graph_name for n in new_nodes}
        )
        for n in [K_T_node, qk_matmul, scale_mul, add_node,
                  softmax_node, V_T_node, sv_matmul,
                  post_transpose, post_reshape]:
            if n not in self.nodes_to_remove:
                self.nodes_to_remove.append(n)

        return window_size
