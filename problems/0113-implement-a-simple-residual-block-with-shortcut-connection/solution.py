import numpy as np

def residual_block(x: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    # 因为tensor的特性，所以会自动boardcast和对齐?
    res = w1 @ x
    res = np.clip(res, 0, None)
    res = w2 @ res
    x = x + res
    x = np.clip(x, 0, None)

    return x