"""Errors raised by the image enhancement engine.

Callers can catch ``EnhancementError`` to handle any image or configuration
problem, or catch a more specific subclass when the difference matters.
"""


class EnhancementError(Exception):
    """Base class for errors raised by the enhancement engine."""


class InvalidImageError(EnhancementError):
    """The supplied image is not a non-empty uint8 RGB NumPy array."""


class InvalidConfigurationError(EnhancementError):
    """A configuration value, configuration object, or preset is invalid."""
