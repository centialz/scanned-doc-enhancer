"""Small pixel and lighting helpers shared by enhancement operations.

Every helper returns a new array; none of them edits its input in place.
Images passed in are already validated as ``uint8`` RGB arrays.
"""

from __future__ import annotations

import cv2
import numpy as np

# Perceived brightness weights applied to red, green, and blue.
_LUMA_RED = 0.299
_LUMA_GREEN = 0.587
_LUMA_BLUE = 0.114

# Used when dividing by luminance so black pixels never cause a division by zero.
_LUMINANCE_FLOOR = 1e-3


def luminance(image: np.ndarray) -> np.ndarray:
    """Return perceived brightness of an RGB image as float32 values 0..255."""
    rgb = image.astype(np.float32)
    result = (
        _LUMA_RED * rgb[..., 0]
        + _LUMA_GREEN * rgb[..., 1]
        + _LUMA_BLUE * rgb[..., 2]
    )
    return result.astype(np.float32, copy=False)


def luminance_to_uint8(values: np.ndarray) -> np.ndarray:
    """Round and clamp a float luminance array to ``uint8``."""
    return np.clip(np.rint(values), 0.0, 255.0).astype(np.uint8)


def float_rgb_to_uint8(rgb: np.ndarray) -> np.ndarray:
    """Round and clamp a float RGB array to ``uint8``."""
    return np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)


def apply_new_luminance(
    image: np.ndarray,
    old_luminance: np.ndarray,
    new_luminance: np.ndarray,
) -> np.ndarray:
    """Return an RGB image whose brightness follows ``new_luminance``.

    Every colour channel is scaled by the same per-pixel factor, which keeps
    hues intact while changing brightness. The result is clipped to 0..255.
    """
    rgb = image.astype(np.float32)
    scale = new_luminance / np.maximum(old_luminance, _LUMINANCE_FLOOR)
    return float_rgb_to_uint8(rgb * scale[..., None])


def estimate_background(
    image: np.ndarray,
    working_size: int = 512,
) -> np.ndarray:
    """Estimate the smooth paper brightness behind text and other marks.

    The image is converted to luminance, resized so its longest side is at
    most ``working_size`` pixels, and passed through a morphological closing
    with a large kernel. Closing removes dark features such as text strokes
    while keeping the bright paper around them. A Gaussian blur then smooths
    the field so it can represent gradual shadows and lighting changes.

    The returned float32 array has the same height and width as ``image``
    and contains values in the 0..255 range. It is a new array.
    """
    gray = luminance_to_uint8(luminance(image))
    height, width = gray.shape

    scale = min(1.0, float(working_size) / float(max(height, width)))
    small_width = max(1, int(round(width * scale)))
    small_height = max(1, int(round(height * scale)))
    downscaled = (small_width, small_height) != (width, height)
    if downscaled:
        small = cv2.resize(
            gray,
            (small_width, small_height),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = gray

    if min(small_height, small_width) < 3:
        background = small.astype(np.float32)
    else:
        # A kernel around half of the shorter side removes text strokes and
        # thick marks, with a cap that keeps morphology fast on big pages.
        kernel_size = int(round(min(small_height, small_width) / 2.0))
        kernel_size = max(3, min(63, kernel_size))
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (kernel_size, kernel_size)
        )
        closed = cv2.morphologyEx(
            small,
            cv2.MORPH_CLOSE,
            kernel,
            borderType=cv2.BORDER_REPLICATE,
        )
        sigma = max(1.0, min(small_height, small_width) / 20.0)
        background = cv2.GaussianBlur(
            closed.astype(np.float32),
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REPLICATE,
        )

    if downscaled:
        background = cv2.resize(
            background,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
    return np.ascontiguousarray(background, dtype=np.float32)
