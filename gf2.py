import numpy as np

def gf2_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.uint8) % 2
    b = np.asarray(b, dtype=np.uint8) % 2
    return (a @ b) % 2
        
def gf2_inverse(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.uint8) % 2
    n = m.shape[0]
    assert m.shape == (n, n)
    aug = np.concatenate([m.copy(), np.eye(n, dtype=np.uint8)], axis=1)
    r = 0
    for c in range(n):
        pivot = None
        for rr in range(r, n):
            if aug[rr, c] == 1:
                pivot = rr
                break
        if pivot is None:
            raise ValueError('Matrix is singular over GF(2)')
        if pivot != r:
            aug[[r, pivot]] = aug[[pivot, r]]
        for rr in range(n):
            if rr != r and aug[rr, c] == 1:
                aug[rr] ^= aug[r]
        r += 1
    inv = aug[:, n:] % 2
    return inv
        