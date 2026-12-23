"""Central enhancement pipeline combining all configurable operations."""

from __future__ import annotations

import numpy as np

from .background import whiten_background
from .config import EnhancementConfig
from .contrast import enhance_contrast
from .denoise import reduce_noise
from .errors import InvalidConfigurationError
from .illumination import correct_illumination
from .sharpening import sharpen_text
from .validation import validate_rgb_image


def enhance_image(
    image: np.ndarray,
    config: EnhancementConfig | None = None,
) -> np.ndarray:
    """Enhance an RGB document image and return a new RGB image.

    The input image is never modified. Each operation can be enabled or
    disabled independently through ``config``, and operations whose
    ``strength`` is 0.0 leave the pixels unchanged. Operations run in this
    order:

    1. Illumination correction (shadows and uneven lighting)
    2. Background whitening (clean paper)
    3. Noise reduction (scanning noise)
    4. Adaptive contrast enhancement (clearer text)
    5. Text sharpening (crisper edges)

    Parameters
    ----------
    image:
        A ``uint8`` RGB NumPy array of shape ``(height, width, 3)``.
    config:
        Settings for every operation. ``None`` uses
        ``EnhancementConfig()`` with its default balanced settings.

    Returns
    -------
    np.ndarray
        A new ``uint8`` RGB array with the same shape as ``image``.

    Raises
    ------
    InvalidImageError
        If ``image`` is not a non-empty ``uint8`` RGB NumPy array.
    InvalidConfigurationError
        If ``config`` is not an :class:`EnhancementConfig` or ``None``.
    """
    validate_rgb_image(image)
    cfg = EnhancementConfig() if config is None else config
    if not isinstance(cfg, EnhancementConfig):
        raise InvalidConfigurationError(
            "enhance_image expects an EnhancementConfig or None."
        )

    # Work on a copy so even a configuration with every step disabled
    # returns a fresh array rather than the caller's input.
    working = image.copy()
    if cfg.illumination.enabled:
        working = correct_illumination(working, cfg.illumination)
    if cfg.background_whitening.enabled:
        working = whiten_background(working, cfg.background_whitening)
    if cfg.noise_reduction.enabled:
        working = reduce_noise(working, cfg.noise_reduction)
    if cfg.contrast.enabled:
        working = enhance_contrast(working, cfg.contrast)
    if cfg.sharpening.enabled:
        working = sharpen_text(working, cfg.sharpening)
    return working
