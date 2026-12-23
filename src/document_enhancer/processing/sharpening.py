"""Halo-limited text sharpening using a luminance unsharp mask."""

from __future__ import annotations

import cv2
import numpy as np

from .config import SharpeningConfig
from .errors import InvalidConfigurationError
from .image_utils import apply_new_luminance, luminance
from .validation import validate_rgb_image


def sharpen_text(
    image: np.ndarray,
    config: SharpeningConfig | None = None,
) -> np.ndarray:
    """Improve text clarity without creating excessive halos.

    An unsharp mask is computed from perceived brightness. Small brightness
    differences below ``config.threshold`` are ignored so paper noise is not
    amplified, and the adjustment applied to any pixel is clamped to
    ``config.max_overshoot`` levels so edges cannot produce strong halos.
    Colour is preserved by scaling channels with the brightness change.

    Parameters
    ----------
    image:
        A ``uint8`` RGB NumPy array of shape ``(height, width, 3)``.
    config:
        Sharpening settings. ``None`` uses the defaults.

    Returns
    -------
    np.ndarray
        A new ``uint8`` RGB array with the same shape.
    """
    validate_rgb_image(image)
    cfg = SharpeningConfig() if config is None else config
    if not isinstance(cfg, SharpeningConfig):
        raise InvalidConfigurationError(
            "sharpen_text expects a SharpeningConfig or None."
        )
    if not cfg.enabled or cfg.strength == 0.0:
        return image.copy()

    lum = luminance(image)
    blurred = cv2.GaussianBlur(
        lum,
        (0, 0),
        sigmaX=float(cfg.radius),
        sigmaY=float(cfg.radius),
        borderType=cv2.BORDER_REPLICATE,
    )
    detail = lum - blurred

    # Ignore subtle texture/noise below the threshold (coring).
    effective_detail = np.where(
        np.abs(detail) >= float(cfg.threshold),
        detail,
        0.0,
    )
    # Clamp the correction to bound bright and dark halos around edges.
    effective_detail = np.clip(
        effective_detail,
        -float(cfg.max_overshoot),
        float(cfg.max_overshoot),
    )
    adjusted_lum = np.clip(
        lum + float(cfg.strength) * effective_detail,
        0.0,
        255.0,
    )
    return apply_new_luminance(image, lum, adjusted_lum)
