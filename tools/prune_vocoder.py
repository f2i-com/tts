"""Calibrated channel pruning and low-bit quantization for Vocos MLPs."""
import numpy as np


GROUP = 32
MIN_SCALE = 1e-7


def scale_table(scales):
    """Map group scales to a logarithmic TTSN float16 table and uint8 indices."""
    scales = np.asarray(scales, dtype=float)
    if (not scales.size or not np.isfinite(scales).all() or scales.min() < 0
            or scales.max() > np.finfo(np.float16).max):
        raise ValueError("expected nonnegative, finite scales within float16 range")
    logs = np.log(np.maximum(scales, MIN_SCALE))
    lo, hi = logs.min(), logs.max()
    table = np.exp(np.linspace(lo, hi, 256)).astype("<f2")
    if lo == hi:
        return table, np.zeros(scales.shape, dtype=np.uint8)
    indices = np.rint((logs - lo) * 255 / (hi - lo)).clip(0, 255)
    return table, indices.astype(np.uint8)


def _select(weights, gamma, covariance, width):
    """Iteratively remove channels with the smallest estimated residual error."""
    active = np.arange(weights.shape[1])
    inverse = np.linalg.inv(covariance)
    while len(active) > width:
        # Weight the output error by the block's residual gain. The inverse
        # diagonal accounts for how well the other channels predict each one.
        loss = ((gamma[:, None] * weights) ** 2).sum(0) / np.diag(inverse)
        order = np.argsort(loss)
        count = min(len(active) - width, GROUP)
        drop, keep = order[:count], np.sort(order[count:])

        # Refit surviving weights and update the inverse by a Schur complement
        # so the next round scores channels in the smaller model.
        cross = inverse[np.ix_(keep, drop)]
        projection = np.linalg.solve(inverse[np.ix_(drop, drop)], cross.T)
        weights = weights[:, keep] - weights[:, drop] @ projection
        inverse = inverse[np.ix_(keep, keep)] - cross @ projection
        active = active[keep]

    # Give GPTQ the most variable activations first, with the most remaining
    # columns available to compensate their quantization error.
    return active[np.argsort(-np.diag(covariance)[active])]


def _quantize(weights, covariance, levels):
    """Fit group scales, then apply GPTQ using the actual stored scales."""
    rows, cols = weights.shape
    groups = weights.reshape(rows, -1, GROUP)
    low, high = {3: (-1, 1), 8: (-4, 3), 16: (-8, 7)}[levels]
    scales = np.maximum(abs(groups).max(2) / high, MIN_SCALE)
    for _ in range(5):
        codes = np.rint(groups / scales[:, :, None]).clip(low, high)
        fit = (groups * codes).sum(2) / np.maximum((codes * codes).sum(2), 1)
        scales = np.maximum(fit, MIN_SCALE)

    table, indices = scale_table(scales)
    stored = table.astype(float)[indices]
    upper = np.linalg.cholesky(np.linalg.inv(covariance)).T
    codes = np.empty(weights.shape, dtype=np.int8)
    # Apply errors immediately within each block. Defer the update of later
    # columns to one matrix multiplication per block.
    for start in range(0, cols, 64):
        end = min(start + 64, cols)
        errors = np.empty((rows, end - start))
        for j in range(start, end):
            scale = stored[:, j // GROUP]
            codes[:, j] = np.rint(weights[:, j] / scale).clip(low, high)
            error = (weights[:, j] - codes[:, j] * scale) / upper[j, j]
            errors[:, j - start] = error
            weights[:, j:end] -= error[:, None] * upper[j, j:end]
        weights[:, end:] -= errors @ upper[start:end, end:]

    decoded = codes.reshape(rows, -1, GROUP) * stored[:, :, None]
    return codes, scales, decoded.reshape(rows, cols)


def prune(w1, b1, w2, b2, gamma, x, width, *, levels=16):
    """Narrow a Vocos MLP using post-GELU calibration frames x [frames, hidden].

    Return row indices for w1 and b1, signed integer codes for w2, one scale
    per group of 32 weights, and an output bias preserving the mean response.
    The TTSN entropy coder can store ternary, 3-bit or 4-bit values in the
    same format. Only the output projection uses the reduced alphabet.
    Use scale_table(scales) to serialize the scales. Inputs are unchanged.
    """
    if levels not in (3, 8, 16):
        raise ValueError("expected 3, 8 or 16 quantization levels")
    w1, b1, b2, gamma = map(np.asarray, (w1, b1, b2, gamma))
    w2 = np.asarray(w2, dtype=float)
    x = np.asarray(x, dtype=np.float32)
    if w1.ndim != 2 or not w1.size:
        raise ValueError("expected a nonempty input projection matrix")
    hidden, channels = w1.shape
    if (w2.shape != (channels, hidden) or b1.shape != (hidden,)
            or b2.shape != (channels,) or gamma.shape != (channels,)):
        raise ValueError("inconsistent vocoder MLP dimensions")
    if (not isinstance(width, (int, np.integer)) or not 0 < width <= hidden
            or width % GROUP):
        raise ValueError("width must be a positive multiple of 32 within the hidden size")
    if x.ndim != 2 or x.shape[1] != hidden or len(x) < 2:
        raise ValueError("expected at least two calibration frames of hidden activations")
    if not all(np.isfinite(a).all() for a in (w1, b1, w2, b2, gamma, x)):
        raise ValueError("expected finite weights and calibration data")

    mean = x.mean(0)
    centered = x - mean
    covariance = (centered.T @ centered / len(x)).astype(float)
    del centered
    # A small ridge stabilizes the fit for correlated or inactive channels.
    ridge = 0.005 * covariance.trace() / hidden
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("calibration frames must have finite, nonzero variance")
    covariance.flat[::hidden + 1] += ridge
    keep = _select(w2, gamma, covariance, int(width))

    # Solve once in the final channel order to avoid carrying roundoff from
    # incremental updates into the quantizer.
    drop = np.setdiff1d(np.arange(hidden), keep)
    retained = covariance[np.ix_(keep, keep)]
    target = covariance[np.ix_(keep, drop)] @ w2[:, drop].T
    fitted = w2[:, keep] + np.linalg.solve(retained, target).T
    codes, scales, decoded = _quantize(fitted, retained, levels)
    bias = b2 + w2 @ mean - decoded @ mean[keep]
    return keep, codes, scales, bias
