"""Adaptive contrast enhancement that preserves grayscale detail.

The black and white points are chosen from the image's own brightness
percentiles. Low-contrast scans get a useful stretch, while already
full-range images are left essentially unchanged. The mapping is monotonic
and linear between those points, so intermediate gray levels stay ordered
instead of being thresholded into pure black and white.
"""

from __future__ import annotations

import numpy as np

from .config import ContrastConfig
from .errors import InvalidConfigurationError
from .image_utils import apply_new_luminance, luminance
from .validation import validate_rgb_image


def enhance_contrast(
    image: np.ndarray,
    config: ContrastConfig | None = None,
) -> np.ndarray:
    """Improve text visibility without destroying grayscale detail.

    Perceived brightness is stretched so that the configured lower
    percentile maps toward black and the upper percentile maps toward
    white. The result is blended with the original brightness according to
    ``config.strength``. The mapping is smooth, monotonic, and applied to
    colour channels as a common brightness scale, which keeps hue intact
    and retains intermediate gray levels.

    Parameters
    ----------
    image:
        A ``uint8`` RGB NumPy array of shape ``(height, width, 3)``.
    config:
        Contrast settings. ``None`` uses the defaults.

    Returns
    -------
    np.ndarray
        A new ``uint8`` RGB array with the same shape.
    """
    validate_rgb_image(image)
    cfg = ContrastConfig() if config is None else config
    if not isinstance(cfg, ContrastConfig):
        raise InvalidConfigurationError(
            "enhance_contrast expects a ContrastConfig or None."
        )
    if not cfg.enabled or cfg.strength == 0.0:
        return image.copy()

    lum = luminance(image)
    low = float(np.percentile(lum, cfg.lower_percentile))
    high = float(np.percentile(lum, cfg.upper_percentile))
    span = high - low
    if span <= 0.0 or span < cfg.min_range:
        # The image is effectively flat; stretching would only amplify noise.
        return image.copy()

    stretched = np.clip((lum - low) * (255.0 / span), 0.0, 255.0)
    adjusted_lum = lum + cfg.strength * (stretched - lum)
    adjusted_lum = np.clip(adjusted_lum, 0.0, 255.0)
    return apply_new_luminance(image, lum, adjusted_lum)
