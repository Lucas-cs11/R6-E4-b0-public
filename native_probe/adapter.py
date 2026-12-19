"""Opt-in exact matrix backends. No global solver modifications."""
import ctypes as ct
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
INF = (1 << 63) - 1


def pack(n, edges):
    if not 1 <= n <= 399:
        return None
    scale = 1
    for u, v, c in edges:
        if not (0 <= u < n and 0 <= v < n and type(c) in (int, Fraction)):
            return None
        scale = math.lcm(scale, c.denominator)
        if scale >= INF:
            return None
    matrix = [INF] * (n * n)
    for i in range(n):
        matrix[i*n+i] = 0
    for u, v, c in edges:
        value = c.numerator * (scale // c.denominator)
        if 2 * n * abs(value) >= INF:
            return None
        matrix[u*n+v] = min(value, matrix[u*n+v])
    return scale, matrix


def unpack(n, scale, data):
    values = {value: Fraction(value, scale) for value in set(data) if value != INF}
    values[INF] = None
    return [[values[x] for x in data[i:i+n]] for i in range(0, n*n, n)]


def cpu_backend(reference):
    function = ct.CDLL(str(HERE / 'closure.so')).close_matrix
    function.argtypes = (ct.POINTER(ct.c_longlong), ct.c_int)
    function.restype = ct.c_int

    def close(n, constraints):
        edges = tuple(constraints)
        encoded = pack(n, edges)
        if encoded is None:
            return reference(n, edges)
        scale, matrix = encoded
        data = (ct.c_longlong * len(matrix))(*matrix)
        if function(data, n):
            return None
        return unpack(n, scale, data[:])
    return close


def gpu_backend(cpu):
    import cupy as cp
    import numpy as np
    kernel = cp.RawKernel((HERE / 'closure.cu').read_text(), 'close_batch')

    def batch(n, systems):
        edges = [tuple(system) for system in systems]
        if not edges:
            return []
        if len(edges) > 64:
            raise ValueError('bounded batch required')
        encoded = [pack(n, system) for system in edges]
        if any(item is None for item in encoded):
            return [cpu(n, system) for system in edges]
        matrices = cp.asarray(np.array([item[1] for item in encoded], dtype=np.int64))
        rejected = cp.zeros(len(edges), dtype=cp.int32)
        kernel((len(edges),), (256,), (matrices, np.int32(n), rejected))
        result = matrices.get().tolist()
        flags = rejected.get()
        return [None if flags[i] else unpack(n, encoded[i][0], row)
                for i, row in enumerate(result)]
    return batch
