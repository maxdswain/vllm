# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bidirectional DeBERTa attention and Knowledgator/FlashDeBERTa (Apache-2.0)."""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _flash_deberta_fwd_kernel(
    Q,
    K,
    V,
    POS_KEY,
    POS_QUERY,
    REL_POS,
    OUT,
    LENGTHS,
    q_stride,
    k_stride,
    v_stride,
    pk_stride,
    pq_stride,
    out_stride,
    rel_stride,
    scale: tl.constexpr,
    D: tl.constexpr,
    SPAN: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    batch = tl.program_id(2).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    length = tl.load(LENGTHS + batch)
    Q += batch * q_stride[0] + head * q_stride[1]
    K += batch * k_stride[0] + head * k_stride[1]
    V += batch * v_stride[0] + head * v_stride[1]
    OUT += batch * out_stride[0] + head * out_stride[1]
    POS_KEY += batch * pk_stride[0] + head * pk_stride[1]
    POS_QUERY += batch * pq_stride[0] + head * pq_stride[1]

    q = tl.load(
        Q + rows[:, None] * q_stride[2] + dims[None, :] * q_stride[3],
        mask=(rows[:, None] < length) & (dims[None, :] < D),
        other=0,
    )
    maximum = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    denominator = tl.zeros((BLOCK_M,), tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    for start in range(0, tl.cdiv(length, BLOCK_N) * BLOCK_N, BLOCK_N):
        keys = start + cols
        k = tl.load(
            K + dims[:, None] * k_stride[3] + keys[None, :] * k_stride[2],
            mask=(keys[None, :] < length) & (dims[:, None] < D),
            other=0,
        )
        v = tl.load(
            V + keys[:, None] * v_stride[2] + dims[None, :] * v_stride[3],
            mask=(keys[:, None] < length) & (dims[None, :] < D),
            other=0,
        )
        scores = tl.dot(q, k, input_precision=DOT_PRECISION) * scale
        valid = (rows[:, None] < length) & (keys[None, :] < length)
        # All layers share the encoder's bucket table. HF transposes the p2c gather.
        rel = tl.load(
            REL_POS + rows[:, None] * rel_stride[0] + keys[None, :] * rel_stride[1],
            valid,
            0,
        )
        rev = tl.load(
            REL_POS + keys[None, :] * rel_stride[0] + rows[:, None] * rel_stride[1],
            valid,
            0,
        )
        c2p = tl.minimum(tl.maximum(SPAN + rel.to(tl.int32), 0), 2 * SPAN - 1)
        p2c = tl.minimum(tl.maximum(SPAN - rev.to(tl.int32), 0), 2 * SPAN - 1)
        scores += (
            tl.load(
                POS_KEY + rows[:, None] * pk_stride[2] + c2p * pk_stride[3], valid, 0
            )
            * scale
        )
        scores += (
            tl.load(
                POS_QUERY + keys[None, :] * pq_stride[2] + p2c * pq_stride[3], valid, 0
            )
            * scale
        )
        scores = tl.where(keys[None, :] < length, scores, -float("inf"))
        next_maximum = tl.maximum(maximum, tl.max(scores, 1))
        correction = tl.exp(maximum - next_maximum)
        probabilities = tl.exp(scores - next_maximum[:, None])
        accumulator *= correction[:, None]
        accumulator += tl.dot(
            probabilities.to(q.dtype), v, input_precision=DOT_PRECISION
        )
        denominator = denominator * correction + tl.sum(probabilities, 1)
        maximum = next_maximum

    result = accumulator / denominator[:, None]
    tl.store(
        OUT + rows[:, None] * out_stride[2] + dims[None, :] * out_stride[3],
        result,
        mask=(rows[:, None] < length) & (dims[None, :] < D),
    )


def flash_deberta_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_lengths: torch.Tensor,
    pos_key: torch.Tensor,
    pos_query: torch.Tensor,
    relative_pos: torch.Tensor,
) -> torch.Tensor:
    """Attend within right-padded sequences using GLiNER's c2p and p2c scores.

    Q/K/V have shape `(batch, heads, length, head_dim)`; position scores have
    shape `(batch, heads, length, 2 * span)`. CPU models use Transformers instead.
    """
    batch, heads, length, width = q.shape
    assert k.shape == v.shape == q.shape
    assert relative_pos.shape == (length, length)
    span = pos_key.shape[-1] // 2
    output = torch.zeros_like(q)
    precision = (
        "tf32x3"
        if not current_platform.is_rocm()
        and torch.cuda.get_device_capability(q.device.index)[0] >= 8
        else "ieee"
    )
    with torch.accelerator.device_index(q.device.index):
        _flash_deberta_fwd_kernel[(triton.cdiv(length, 32), heads, batch)](
            q,
            k,
            v,
            pos_key,
            pos_query,
            relative_pos,
            output,
            seq_lengths,
            q.stride(),
            k.stride(),
            v.stride(),
            pos_key.stride(),
            pos_query.stride(),
            output.stride(),
            relative_pos.stride(),
            (3 * width) ** -0.5,
            width,
            span,
            BLOCK_D=max(16, triton.next_power_of_2(width)),
            BLOCK_M=32,
            BLOCK_N=32,
            DOT_PRECISION=precision,
            num_warps=4,
            num_stages=1,
        )
    return output
