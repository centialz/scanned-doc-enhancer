"""Edge-preserving noise reduction for scanned pages."""

from __future__ import annotations

import cv2
import numpy as np

from .config import NoiseReductionConfig
from .errors import InvalidConfigurationError
from .image_utils import float_rgb_to_uint8
from .validation import validate_rgb_image


def reduce_noise(
    image: np.ndarray,
    config: NoiseReductionConfig | None = None,
) -> np.ndarray:
    """Reduce scanning noise while keeping text edges sharp.

    A bilateral filter smooths pixels that are similar in colour and close
    together, but stops across strong brightness edges. Its result is
    blended with the original image by ``config.strength``. Colour is
    filtered in RGB channels directly, so channel order is preserved.

    Parameters
    ----------
    image:
        A ``uint8`` RGB NumPy array of shape ``(height, width, 3)``.
    config:
        Noise reduction settings. ``None`` uses the defaults.

    Returns
    -------
    np.ndarray
        A new ``uint8`` RGB array with the same shape.
    """
    validate_rgb_image(image)
    cfg = NoiseReductionConfig() if config is None else config
    if not isinstance(cfg, NoiseReductionConfig):
        raise InvalidConfigurationError(
            "reduce_noise expects a NoiseReductionConfig or None."
        )
    if not cfg.enabled or cfg.strength == 0.0:
        return image.copy()

    height, width = image.shape[:2]
    if min(height, width) < 3:
        # A neighborhood filter has nothing to average on a 1-2 pixel image.
        return image.copy()

    denoised = cv2.bilateralFilter(
        image,
        d=int(cfg.diameter),
        sigmaColor=float(cfg.sigma_color),
        sigmaSpace=float(cfg.sigma_space),
    )
    if cfg.strength == 1.0:
        return np.ascontiguousarray(denoised).copy()

    original = image.astype(np.float32)
    blended = (1.0 - cfg.strength) * original + cfg.strength * denoised.astype(
        np.float32
    )
    return float_rgb_to_uint8(blended)
