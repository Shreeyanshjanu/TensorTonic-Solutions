
import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Vectorized sigmoid function.
    """
    arr = np.array(x, dtype=float)

    if arr.ndim == 0:
        return float(1 / (1 + np.exp(-arr)))

    ans = []

    for y in arr:
        temp = 1 / (1 + np.exp(-y))
        ans.append(temp)

    return np.array(ans)
