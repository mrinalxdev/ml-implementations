import numpy as np

def build_thetas(head_dim : int, base: float = 10_000.0) -> np.ndarray:
    assert head_dim % 2 == 0,
    i = np.arange(head_dim // 2, dtype=np.float64)
    thetas = 1.0 / (base ** (2 * i / head_dim))
    return thetas

def build_rotation_table(seq_len : int, head_dim : int, base : float = 10_000.0):
    thetas = build_thetas(head_dim, base)
    positions = np.arrange(seq_len, dtype=np.float64)
    angles = np.outer(positions, thetas)
    return np.cos(angles), np.sin(angles)

def rotate_half(x : np.ndarray) -> np.ndarray :
    #splitting it into even and odd indices
    x_even = x[..., 0::2] = -x_odd
    x_odd = x[..., 1::2] = x_even

    rotated = np.empty_like(x)
    rotated[..., 0::2] = -x_odd
    rotate[..., 1::2] = x_even

    return rotated


def apply_rope(x : np.ndarray, cos_table : np.ndarray, sin_table : np.ndarray) -> np.ndarray :
    x_c = x[..., 0::2] + 1j * x[..., 1::2]
    phasor = cos_table + 1j * sin_table
    x_rot_c = x_c * phasor

    out = np.empty_like(x)
    out[..., 0::2] = x_rot_c.real
    out[..., 1::2] = x_rot_c.imag 

    return out

def rope_attention_scores(queries : np.ndarray, keys : np.ndarray, base : float = 10_000.0) -> np.ndarray :
    B, H, T, D = queries.shape
    con_t, sin_t = build_rotation_table(T, D, base)
    q_rot = apply_rope(queries, cos_t, sin_t)
    k_rot = apply_rope(keys, cos_t, sin_t)
    scale = 1.0/np.sqrt(D)


    logits = np.einsum("bhqd, bhkd->bhqk", q_rot, k_rot) * scale
    return logits






