import numpy as np

def _rotate_half(x : np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    out[..., 0::2] = -x[..., 1::2]
    out[..., 1::2] = x[..., 0::2]


    return out


def yarn_thetas(head_dim : int, L_train: int, L_eval: int, base : float = 10_000.0, alpha: float = 1.0, beta: float = 32.0) -> np.ndarray :
    assert head_dim % 2 == 0
    s = L_eval / L_train
    i = np.arange(head_dim // 2, dtype=np.float64)
    theta = 1.0 / (base ** (2 * i / head_dim))
    wavelength = 2 * np.pi / theta

    with np.errstate(divide="ignore", invalid="ignore"):
        raw = (wavelength / L_train - alpha) / (beta - alpha)
    ramp = np.clip(np.where(np.isfinite(raw), raw, 1.0), 0.0, 1.0)
    divisor = (1.0 - ramp) + ramp * s
    return theta / divisor



def yarn_temprature(L_train : int, L_eval : int) -> float :
    s = L_eval / L_train
    return 0.1 * np.log(s) + 1.0


