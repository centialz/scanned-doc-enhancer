"""Correct shadows and uneven lighting across a document image."""

from __future__ import annotations

import numpy as np

from .config import IlluminationConfig
from .errors import InvalidConfigurationError
from .image_utils import estimate_background, float_rgb_to_uint8
from .validation import validate_rgb_image

# Limit the maximum brightening so very dark noise is not amplified wildly.
_MAX_ILLUMINATION_GAIN = 8.0


def correct_illumination(
    image: np.ndarray,
    config: IlluminationConfig | None = None,
) -> np.ndarray:
    """Flatten uneven lighting while preserving local text contrast.

    A smooth background field is estimated from the image. Every pixel is
    multiplied by the ratio between the bright paper level and that local
    background, raised to ``config.strength``. This lifts shadows and dark
    corners without changing the input image.

    Parameters
    ----------
    image:
        A ``uint8`` RGB NumPy array of shape ``(height, width, 3)``.
    config:
        Illumination settings. ``None`` uses the defaults.

    Returns
    -------
    np.ndarray
        A new ``uint8`` RGB array with the same shape.
    """
    validate_rgb_image(image)
    cfg = IlluminationConfig() if config is None else config
    if not isinstance(cfg, IlluminationConfig):
        raise InvalidConfigurationError(
            "correct_illumination expects an IlluminationConfig or None."
        )
    if not cfg.enabled or cfg.strength == 0.0:
        return image.copy()

    background = estimate_background(image, cfg.background_scale)
    # The bright end of the estimated paper sets the common target level.
    # A uniform image has target == background, so it is left unchanged.
    target = max(float(np.percentile(background, 95)), 1.0)
    ratio = target / np.maximum(background, 1.0)
    ratio = np.clip(ratio, 0.0, _MAX_ILLUMINATION_GAIN)
    gain = np.power(ratio, cfg.strength).astype(np.float32)

    rgb = image.astype(np.float32) * gain[..., None]
    return float_rgb_to_uint8(rgb)
