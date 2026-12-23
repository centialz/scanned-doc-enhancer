"""Built-in enhancement presets: Natural, Clean, and High Contrast.

Presets are starting points, not measured guarantees of visual quality.
Each returns a fresh immutable ``EnhancementConfig`` that can be inspected
or adjusted with ``dataclasses.replace``.
"""

from __future__ import annotations

from enum import Enum
from typing import Callable

from .config import (
    BackgroundWhiteningConfig,
    ContrastConfig,
    EnhancementConfig,
    IlluminationConfig,
    NoiseReductionConfig,
    SharpeningConfig,
)
from .errors import InvalidConfigurationError


class Preset(str, Enum):
    """Names of the built-in enhancement presets."""

    NATURAL = "natural"
    CLEAN = "clean"
    HIGH_CONTRAST = "high_contrast"


def natural_config() -> EnhancementConfig:
    """Return a subtle preset that preserves some paper texture."""
    return EnhancementConfig(
        illumination=IlluminationConfig(
            enabled=True, strength=0.35, background_scale=512
        ),
        background_whitening=BackgroundWhiteningConfig(
            enabled=True, strength=0.25, background_scale=512
        ),
        noise_reduction=NoiseReductionConfig(
            enabled=True,
            strength=0.25,
            diameter=3,
            sigma_color=20.0,
            sigma_space=20.0,
        ),
        contrast=ContrastConfig(
            enabled=True,
            strength=0.25,
            lower_percentile=1.0,
            upper_percentile=99.0,
            min_range=4.0,
        ),
        sharpening=SharpeningConfig(
            enabled=True,
            strength=0.25,
            radius=1.0,
            threshold=2.5,
            max_overshoot=16.0,
        ),
    )


def clean_config() -> EnhancementConfig:
    """Return a balanced preset for background cleaning and clearer text."""
    return EnhancementConfig(
        illumination=IlluminationConfig(
            enabled=True, strength=0.75, background_scale=512
        ),
        background_whitening=BackgroundWhiteningConfig(
            enabled=True, strength=0.75, background_scale=512
        ),
        noise_reduction=NoiseReductionConfig(
            enabled=True,
            strength=0.5,
            diameter=5,
            sigma_color=35.0,
            sigma_space=35.0,
        ),
        contrast=ContrastConfig(
            enabled=True,
            strength=0.6,
            lower_percentile=1.0,
            upper_percentile=99.0,
            min_range=4.0,
        ),
        sharpening=SharpeningConfig(
            enabled=True,
            strength=0.55,
            radius=1.2,
            threshold=1.8,
            max_overshoot=24.0,
        ),
    )


def high_contrast_config() -> EnhancementConfig:
    """Return a stronger preset for cleaner separation of text and paper."""
    return EnhancementConfig(
        illumination=IlluminationConfig(
            enabled=True, strength=0.95, background_scale=512
        ),
        background_whitening=BackgroundWhiteningConfig(
            enabled=True, strength=0.95, background_scale=512
        ),
        noise_reduction=NoiseReductionConfig(
            enabled=True,
            strength=0.45,
            diameter=5,
            sigma_color=35.0,
            sigma_space=35.0,
        ),
        contrast=ContrastConfig(
            enabled=True,
            strength=1.0,
            lower_percentile=1.0,
            upper_percentile=99.0,
            min_range=4.0,
        ),
        sharpening=SharpeningConfig(
            enabled=True,
            strength=0.7,
            radius=1.2,
            threshold=1.2,
            max_overshoot=28.0,
        ),
    )


_PRESET_FACTORIES: dict[str, Callable[[], EnhancementConfig]] = {
    "natural": natural_config,
    "clean": clean_config,
    "high_contrast": high_contrast_config,
    "highcontrast": high_contrast_config,
}


def preset_config(name: Preset | str) -> EnhancementConfig:
    """Return a configuration for a preset name.

    ``name`` may be a :class:`Preset` or a string such as ``"natural"``,
    ``"clean"``, ``"high_contrast"``, or ``"high contrast"``. Case,
    surrounding whitespace, spaces, and hyphens are ignored.

    Raises
    ------
    InvalidConfigurationError
        If ``name`` is not a recognised preset.
    """
    if isinstance(name, Preset):
        key = name.value
    elif isinstance(name, str):
        key = name.strip().lower().replace("-", "_").replace(" ", "_")
    else:
        raise InvalidConfigurationError(
            "Preset name must be a Preset or a string. "
            f"Received: {name!r}."
        )

    factory = _PRESET_FACTORIES.get(key)
    if factory is None:
        raise InvalidConfigurationError(
            f"Unknown preset {name!r}. Choose from: natural, clean, high_contrast."
        )
    return factory()
