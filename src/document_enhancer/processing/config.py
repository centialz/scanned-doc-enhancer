"""Configuration objects for the image enhancement engine.

Each operation has a small immutable configuration dataclass. Every strength
runs from 0.0 (no effect) to 1.0 (full configured effect), and every
operation can be switched off with ``enabled=False``.

Configuration values are validated as soon as they are created, so invalid
settings fail early with ``InvalidConfigurationError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any

from .errors import InvalidConfigurationError


def _require_bool(value: Any, name: str) -> None:
    """Require a real ``True`` or ``False`` value."""
    if not isinstance(value, bool):
        raise InvalidConfigurationError(
            f"{name} must be True or False. Received: {value!r}."
        )


def _require_real(value: Any, name: str) -> float:
    """Require a finite number, rejecting booleans and non-numeric types."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidConfigurationError(
            f"{name} must be a finite number. Received: {value!r}."
        )
    number = float(value)
    if not math.isfinite(number):
        raise InvalidConfigurationError(
            f"{name} must be a finite number. Received: {value!r}."
        )
    return number


def _require_strength(value: Any, name: str) -> None:
    """Require a number between 0.0 and 1.0 inclusive."""
    number = _require_real(value, name)
    if not 0.0 <= number <= 1.0:
        raise InvalidConfigurationError(
            f"{name} must be between 0.0 and 1.0. Received: {value!r}."
        )


def _require_positive(value: Any, name: str) -> None:
    """Require a finite number greater than zero."""
    number = _require_real(value, name)
    if number <= 0.0:
        raise InvalidConfigurationError(
            f"{name} must be greater than 0. Received: {value!r}."
        )


def _require_non_negative(value: Any, name: str) -> None:
    """Require a finite number greater than or equal to zero."""
    number = _require_real(value, name)
    if number < 0.0:
        raise InvalidConfigurationError(
            f"{name} must be 0 or greater. Received: {value!r}."
        )


def _require_int(value: Any, name: str, minimum: int) -> None:
    """Require a whole number of at least ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise InvalidConfigurationError(
            f"{name} must be a whole number of at least {minimum}. "
            f"Received: {value!r}."
        )
    if int(value) < minimum:
        raise InvalidConfigurationError(
            f"{name} must be a whole number of at least {minimum}. "
            f"Received: {value!r}."
        )


@dataclass(frozen=True)
class IlluminationConfig:
    """Settings for compensating shadows and uneven lighting.

    Attributes
    ----------
    enabled:
        Whether illumination correction runs.
    strength:
        Blend between the original image (0.0) and full correction (1.0).
    background_scale:
        Largest image side, in pixels, used while estimating the lighting
        field. Smaller values are faster; larger values follow local lighting
        changes more closely. Must be a whole number of at least 8.
    """

    enabled: bool = True
    strength: float = 0.7
    background_scale: int = 512

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "illumination.enabled")
        _require_strength(self.strength, "illumination.strength")
        _require_int(self.background_scale, "illumination.background_scale", 8)


@dataclass(frozen=True)
class BackgroundWhiteningConfig:
    """Settings for cleaning paper backgrounds toward white.

    Attributes
    ----------
    enabled:
        Whether background whitening runs.
    strength:
        Blend between the original background (0.0) and white (1.0).
    background_scale:
        Largest image side, in pixels, used while estimating the paper
        background. Must be a whole number of at least 8.
    """

    enabled: bool = True
    strength: float = 0.6
    background_scale: int = 512

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "background_whitening.enabled")
        _require_strength(self.strength, "background_whitening.strength")
        _require_int(
            self.background_scale, "background_whitening.background_scale", 8
        )


@dataclass(frozen=True)
class NoiseReductionConfig:
    """Settings for edge-preserving scanning noise reduction.

    Attributes
    ----------
    enabled:
        Whether noise reduction runs.
    strength:
        Blend between the original image (0.0) and the filtered image (1.0).
    diameter:
        Pixel neighborhood diameter used by the bilateral filter. Must be a
        whole number of at least 1.
    sigma_color:
        How different two colours may be before they stop being averaged.
        Larger values smooth more strongly.
    sigma_space:
        How far apart two pixels may be before they stop being averaged.
        Larger values smooth over a wider area.
    """

    enabled: bool = True
    strength: float = 0.4
    diameter: int = 5
    sigma_color: float = 35.0
    sigma_space: float = 35.0

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "noise_reduction.enabled")
        _require_strength(self.strength, "noise_reduction.strength")
        _require_int(self.diameter, "noise_reduction.diameter", 1)
        _require_positive(self.sigma_color, "noise_reduction.sigma_color")
        _require_positive(self.sigma_space, "noise_reduction.sigma_space")


@dataclass(frozen=True)
class ContrastConfig:
    """Settings for adaptive contrast enhancement.

    Attributes
    ----------
    enabled:
        Whether adaptive contrast enhancement runs.
    strength:
        Blend between the original brightness (0.0) and the stretched
        brightness (1.0).
    lower_percentile:
        Brightness percentile mapped toward black. Must satisfy
        ``0 <= lower_percentile < upper_percentile <= 100``.
    upper_percentile:
        Brightness percentile mapped toward white.
    min_range:
        Minimum gap between the two percentile brightness levels before a
        stretch is applied. Flat images with a smaller range are left alone,
        so sensor noise in an empty page is not amplified.
    """

    enabled: bool = True
    strength: float = 0.5
    lower_percentile: float = 1.0
    upper_percentile: float = 99.0
    min_range: float = 4.0

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "contrast.enabled")
        _require_strength(self.strength, "contrast.strength")
        lower = _require_real(self.lower_percentile, "contrast.lower_percentile")
        upper = _require_real(self.upper_percentile, "contrast.upper_percentile")
        if not 0.0 <= lower < upper <= 100.0:
            raise InvalidConfigurationError(
                "contrast percentiles must satisfy 0 <= lower_percentile "
                f"< upper_percentile <= 100. Received: {lower!r}, {upper!r}."
            )
        _require_non_negative(self.min_range, "contrast.min_range")


@dataclass(frozen=True)
class SharpeningConfig:
    """Settings for luminance-based text sharpening.

    Attributes
    ----------
    enabled:
        Whether sharpening runs.
    strength:
        Blend between the original brightness (0.0) and full sharpening
        (1.0).
    radius:
        Gaussian blur radius, in pixels, used by the unsharp mask. Larger
        values sharpen broader details.
    threshold:
        Minimum brightness difference from the blurred image before a pixel
        is sharpened. Ignores subtle texture and noise.
    max_overshoot:
        Maximum brightness change applied to any pixel, in 0..255 levels.
        Bounds bright and dark halos around edges.
    """

    enabled: bool = True
    strength: float = 0.4
    radius: float = 1.2
    threshold: float = 2.0
    max_overshoot: float = 24.0

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "sharpening.enabled")
        _require_strength(self.strength, "sharpening.strength")
        _require_positive(self.radius, "sharpening.radius")
        _require_non_negative(self.threshold, "sharpening.threshold")
        _require_non_negative(self.max_overshoot, "sharpening.max_overshoot")


@dataclass(frozen=True)
class EnhancementConfig:
    """Configuration for the full enhancement pipeline.

    Each field holds the settings for one independently switchable step.
    The pipeline order is illumination correction, background whitening,
    noise reduction, adaptive contrast, and text sharpening.

    Use the :meth:`natural`, :meth:`clean`, and :meth:`high_contrast`
    classmethods, or the functions in ``presets``, for ready-made settings.
    """

    illumination: IlluminationConfig = field(default_factory=IlluminationConfig)
    background_whitening: BackgroundWhiteningConfig = field(
        default_factory=BackgroundWhiteningConfig
    )
    noise_reduction: NoiseReductionConfig = field(
        default_factory=NoiseReductionConfig
    )
    contrast: ContrastConfig = field(default_factory=ContrastConfig)
    sharpening: SharpeningConfig = field(default_factory=SharpeningConfig)

    def __post_init__(self) -> None:
        components = (
            ("illumination", self.illumination, IlluminationConfig),
            ("background_whitening", self.background_whitening, BackgroundWhiteningConfig),
            ("noise_reduction", self.noise_reduction, NoiseReductionConfig),
            ("contrast", self.contrast, ContrastConfig),
            ("sharpening", self.sharpening, SharpeningConfig),
        )
        for name, value, expected in components:
            if not isinstance(value, expected):
                raise InvalidConfigurationError(
                    f"EnhancementConfig.{name} must be a {expected.__name__}. "
                    f"Received: {value!r}."
                )

    @classmethod
    def natural(cls) -> "EnhancementConfig":
        """Return the subtle Natural preset."""
        from .presets import natural_config

        return natural_config()

    @classmethod
    def clean(cls) -> "EnhancementConfig":
        """Return the balanced Clean preset."""
        from .presets import clean_config

        return clean_config()

    @classmethod
    def high_contrast(cls) -> "EnhancementConfig":
        """Return the High Contrast preset."""
        from .presets import high_contrast_config

        return high_contrast_config()

    @classmethod
    def disabled(cls) -> "EnhancementConfig":
        """Return a configuration with every operation switched off."""
        return cls(
            illumination=IlluminationConfig(enabled=False),
            background_whitening=BackgroundWhiteningConfig(enabled=False),
            noise_reduction=NoiseReductionConfig(enabled=False),
            contrast=ContrastConfig(enabled=False),
            sharpening=SharpeningConfig(enabled=False),
        )
