"""Generate deterministic batched 4D Q/K/V weights for examples/multi_head_attention.kerb.

Binary layout (little-endian float32, row-major, shape [B=2, H=4, T=32, D=16]):
  offset     0: Q [2, 4, 32, 16] (16384 bytes)
  offset 16384: K [2, 4, 32, 16] (16384 bytes)
  offset 32768: V [2, 4, 32, 16] (16384 bytes)
  total: 49152 bytes

Forward pass:
  out = softmax_4d(scale_4d(matmul_batched_4d(Q, transpose_4d_last2(K)), 0.25)) @ V
"""

import math
import struct
import sys
from pathlib import Path

B, H, T, D = 2, 4, 32, 16
INV_SQRT_D = 1.0 / math.sqrt(D)  # 0.25 exact
SLICE_BYTES = B * H * T * D * 4
TOTAL_BYTES = 3 * SLICE_BYTES


def _gen_tensor(seed_offset: int):
    out = []
    for b in range(B):
        heads = []
        for h in range(H):
            rows = []
            for t in range(T):
                row = []
                for d in range(D):
                    val = ((b * 17 + h * 13 + t * 7 + d * 5 + seed_offset) % 19 - 9) * 0.125
                    row.append(val)
                rows.append(row)
            heads.append(rows)
        out.append(heads)
    return out


def _flatten_4d(t):
    return [v for b_mat in t for h_mat in b_mat for row in h_mat for v in row]


def write_weights(path):
    q = _gen_tensor(1)
    k = _gen_tensor(5)
    v = _gen_tensor(11)
    data = b"".join(
        struct.pack(f"<{len(vals)}f", *vals)
        for vals in (_flatten_4d(q), _flatten_4d(k), _flatten_4d(v))
    )
    assert len(data) == TOTAL_BYTES
    Path(path).write_bytes(data)
    return Path(path)


def reference_output():
    q = _gen_tensor(1)
    k = _gen_tensor(5)
    v = _gen_tensor(11)
    out = []
    for b in range(B):
        b_out = []
        for h in range(H):
            qh, kh, vh = q[b][h], k[b][h], v[b][h]
            # scores = scale(Q @ K^T, 0.25) -> [T, T]
            attn_weights = []
            for ti in range(T):
                scores_row = [
                    sum(qh[ti][d] * kh[tj][d] for d in range(D)) * INV_SQRT_D
                    for tj in range(T)
                ]
                peak = max(scores_row)
                exps = [math.exp(s - peak) for s in scores_row]
                denom = sum(exps)
                attn_weights.append([e / denom for e in exps])
            # out = attn_weights @ V -> [T, D]
            h_out = [
                [sum(attn_weights[ti][tj] * vh[tj][d] for tj in range(T)) for d in range(D)]
                for ti in range(T)
            ]
            b_out.append(h_out)
        out.append(b_out)
    return out


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    path = args[0] if args else "mha_weights.bin"
    write_weights(path)
    print(f"wrote {path} ({TOTAL_BYTES} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
