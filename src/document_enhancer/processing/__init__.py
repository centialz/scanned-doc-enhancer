"""Image enhancement steps for scanned document pages.

The package accepts RGB NumPy images (``uint8``, shape
``(height, width, 3)``) and returns new RGB NumPy images without modifying
the input. Each operation can be configured and switched off independently,
and :func:`enhance_image` runs them as one pipeline.

Typical use::

    from document_enhancer.processing import enhance_image
    from document_enhancer.pdf import open_pdf, render_pdf

    with open_pdf("scan.pdf") as pdf:
        rendered = render_pdf(pdf)
    enhanced = enhance_image(rendered.pages[0].image)

Presets:

- :func:`natural_config`: subtle enhancement that keeps some paper texture.
- :func:`clean_config`: balanced background cleaning and text enhancement.
- :func:`high_contrast_config`: stronger separation of text and background.

Presets are starting points and are not a claim of professional visual
quality; visual quality has not been benchmarked.
"""

from .background import whiten_background
from .config import (
    BackgroundWhiteningConfig,
    ContrastConfig,
    EnhancementConfig,
    IlluminationConfig,
    NoiseReductionConfig,
    SharpeningConfig,
)
from .contrast import enhance_contrast
from .denoise import reduce_noise
from .errors import EnhancementError, InvalidConfigurationError, InvalidImageError
from .illumination import correct_illumination
from .pipeline import enhance_image
from .presets import (
    Preset,
    clean_config,
    high_contrast_config,
    natural_config,
    preset_config,
)
from .sharpening import sharpen_text
from .validation import validate_rgb_image

__all__ = [
    "BackgroundWhiteningConfig",
    "ContrastConfig",
    "EnhancementConfig",
    "EnhancementError",
    "IlluminationConfig",
    "InvalidConfigurationError",
    "InvalidImageError",
    "NoiseReductionConfig",
    "Preset",
    "SharpeningConfig",
    "clean_config",
    "correct_illumination",
    "enhance_contrast",
    "enhance_image",
    "high_contrast_config",
    "natural_config",
    "preset_config",
    "reduce_noise",
    "sharpen_text",
    "validate_rgb_image",
    "whiten_background",
]
