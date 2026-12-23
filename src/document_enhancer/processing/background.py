"""Clean paper backgrounds toward white without erasing faint marks."""

from __future__ import annotations

import numpy as np

from .config import BackgroundWhiteningConfig
from .errors import InvalidConfigurationError
from .image_utils import estimate_background, float_rgb_to_uint8
from .validation import validate_rgb_image


def whiten_background(
    image: np.ndarray,
    config: BackgroundWhiteningConfig | None = None,
) -> np.ndarray:
    """Whiten paper while preserving faint text, handwriting, and thin lines.

    Each pixel is scaled by the ratio between white (255) and its local
    estimated paper brightness, blended according to ``config.strength``.
    The scaling is smooth and has no hard threshold, so light strokes stay
    darker than the background instead of being removed. Colour channels
    are scaled together to preserve hue.

    Parameters
    ----------
    image:
        A ``uint8`` RGB NumPy array of shape ``(height, width, 3)``.
    config:
        Whitening settings. ``None`` uses the defaults.

    Returns
    -------
    np.ndarray
        A new ``uint8`` RGB array with the same shape.
    """
    validate_rgb_image(image)
    cfg = BackgroundWhiteningConfig() if config is None else config
    if not isinstance(cfg, BackgroundWhiteningConfig):
        raise InvalidConfigurationError(
            "whiten_background expects a BackgroundWhiteningConfig or None."
        )
    if not cfg.enabled or cfg.strength == 0.0:
        return image.copy()

    background = estimate_background(image, cfg.background_scale)
    white_balance = 255.0 / np.maximum(background, 1.0)
    # Blend between 1.0 (leave the pixel alone) and the white-balance gain.
    gain = (1.0 - cfg.strength) + cfg.strength * white_balance
    gain = np.clip(gain, 0.0, 255.0).astype(np.float32)

    rgb = image.astype(np.float32) * gain[..., None]
    return float_rgb_to_uint8(rgb)
