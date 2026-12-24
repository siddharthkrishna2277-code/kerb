"""Generate the deterministic dummy weight file for examples/tiny_mlp.kerb.

Binary layout (little-endian float32, row-major):
  offset  0: input tensor X   [2, 3]  (24 bytes)
  offset 24: layer-1 weights  [3, 4]  (48 bytes)
  offset 72: layer-2 weights  [4, 3]  (48 bytes)

The forward pass is X -> matmul(W1) -> relu -> matmul(W2) -> softmax.
reference_output() computes the expected result in pure Python.
"""

import math
import struct
import sys
from pathlib import Path

X = [[0.5, -1.0, 2.0], [1.5, 0.25, -0.5]]
W1 = [
    [0.1, 0.5, -0.5, 1.0],
    [-1.0, 0.25, 2.0, 0.5],
    [0.75, -0.25, 0.5, -1.5],
]
W2 = [
    [1.0, -0.5, 0.25],
    [0.5, 1.5, -1.0],
    [-0.25, 0.75, 0.5],
    [0.0, -1.0, 2.0],
]

OFFSETS = {"x": 0, "w1": 24, "w2": 72}
TOTAL_BYTES = 120


def _flatten(matrix):
    return [value for row in matrix for value in row]


def write_weights(path):
    data = b"".join(
        struct.pack(f"<{len(values)}f", *values)
        for values in (_flatten(X), _flatten(W1), _flatten(W2))
    )
    assert len(data) == TOTAL_BYTES
    Path(path).write_bytes(data)
    return Path(path)


def _matmul(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def reference_output():
    hidden = [[max(0.0, value) for value in row] for row in _matmul(X, W1)]
    logits = _matmul(hidden, W2)
    output = []
    for row in logits:
        peak = max(row)
        exps = [math.exp(value - peak) for value in row]
        total = sum(exps)
        output.append([value / total for value in exps])
    return output


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    path = args[0] if args else "dummy_weights.bin"
    write_weights(path)
    print(f"wrote {path} ({TOTAL_BYTES} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
