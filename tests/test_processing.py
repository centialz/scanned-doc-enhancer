"""Tests for the document image enhancement engine.

All images are generated programmatically as uint8 RGB NumPy arrays.
"""

import sys
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from document_enhancer.processing import (  # noqa: E402
    BackgroundWhiteningConfig,
    ContrastConfig,
    EnhancementConfig,
    IlluminationConfig,
    InvalidConfigurationError,
    InvalidImageError,
    NoiseReductionConfig,
    Preset,
    SharpeningConfig,
    clean_config,
    correct_illumination,
    enhance_contrast,
    enhance_image,
    high_contrast_config,
    natural_config,
    preset_config,
    reduce_noise,
    sharpen_text,
    validate_rgb_image,
    whiten_background,
)

OPERATIONS = (
    whiten_background,
    correct_illumination,
    reduce_noise,
    enhance_contrast,
    sharpen_text,
)
ENTRY_POINTS = OPERATIONS + (enhance_image,)
CONFIG_FIELDS = (
    "illumination",
    "background_whitening",
    "noise_reduction",
    "contrast",
    "sharpening",
)


def _document_image() -> np.ndarray:
    """A simple grayscale-in-RGB document with dark, faint, and thin marks."""
    image = np.full((120, 160, 3), 200, dtype=np.uint8)
    image[20:40, 20:80] = 40
    image[60:70, 20:120] = 160
    image[95:96, 10:150] = 100
    return image


def _uneven_lighting_image() -> np.ndarray:
    """A page with a strong left-to-right shadow and dark text-like marks."""
    height, width = 120, 180
    ramp = np.linspace(0.6, 1.0, width, dtype=np.float32)
    paper = 215.0 * ramp[None, :, None]
    paper = np.broadcast_to(paper, (height, width, 1)).astype(np.float32)
    image = np.repeat(np.clip(paper, 0, 255).astype(np.uint8), 3, axis=2)
    image[30:50, 60:120] = 35
    image[80:82, 20:160] = 80
    return image


def _noisy_text_image() -> np.ndarray:
    """A noisy scan with a dark text block on a flat background."""
    rng = np.random.default_rng(123)
    clean = np.full((90, 120, 3), 180.0, dtype=np.float32)
    clean[35:55, 35:85] = 30.0
    noisy = np.clip(clean + rng.normal(0.0, 14.0, clean.shape), 0, 255)
    return noisy.astype(np.uint8)


def _low_contrast_image() -> np.ndarray:
    """A low-contrast page with dark, middle-gray, and paper regions."""
    image = np.full((90, 120, 3), 200, dtype=np.uint8)
    image[20:40, 20:90] = 160
    image[55:70, 20:90] = 180
    return image


def _blurred_text_image() -> np.ndarray:
    """A blurred dark block on a light background for sharpening tests."""
    image = np.full((90, 110, 3), 210, dtype=np.uint8)
    image[30:60, 30:80] = 60
    return cv2.GaussianBlur(image, (0, 0), 1.0)


class EnhancementTestCase(unittest.TestCase):
    """Shared output and immutability assertions."""

    def assert_valid_output(self, source: np.ndarray, output: np.ndarray) -> None:
        self.assertIsInstance(output, np.ndarray)
        self.assertEqual(output.shape, source.shape)
        self.assertEqual(output.dtype, np.uint8)
        self.assertGreaterEqual(int(output.min()), 0)
        self.assertLessEqual(int(output.max()), 255)
        self.assertIsNot(output, source)
        self.assertFalse(np.shares_memory(output, source))

    def run_checked(self, operation, image: np.ndarray, config=None) -> np.ndarray:
        """Run an operation, verify invariants, and verify input immutability."""
        before = image.copy()
        output = operation(image) if config is None else operation(image, config)
        np.testing.assert_array_equal(image, before)
        self.assert_valid_output(image, output)
        return output


class TestInputValidation(EnhancementTestCase):
    def test_rejects_non_arrays(self) -> None:
        bad_inputs = [None, "image", 42, 3.14, [[[0, 0, 0]]], {"image": None}]
        for operation in ENTRY_POINTS:
            for bad in bad_inputs:
                with self.subTest(operation=operation.__name__, bad=bad):
                    with self.assertRaises(InvalidImageError):
                        operation(bad)

    def test_rejects_wrong_dtype(self) -> None:
        for dtype in (np.float32, np.float64, np.int32, np.uint16, np.int16, bool):
            image = np.zeros((8, 8, 3), dtype=dtype)
            for operation in ENTRY_POINTS:
                with self.subTest(operation=operation.__name__, dtype=dtype):
                    with self.assertRaises(InvalidImageError):
                        operation(image)

    def test_rejects_wrong_dimensions_and_channels(self) -> None:
        shapes = [(8,), (8, 8), (8, 8, 1), (8, 8, 2), (8, 8, 4), (2, 8, 8, 3)]
        for shape in shapes:
            image = np.zeros(shape, dtype=np.uint8)
            for operation in ENTRY_POINTS:
                with self.subTest(operation=operation.__name__, shape=shape):
                    with self.assertRaises(InvalidImageError):
                        operation(image)

    def test_rejects_empty_arrays(self) -> None:
        for shape in [(0, 8, 3), (8, 0, 3), (0, 0, 3)]:
            image = np.zeros(shape, dtype=np.uint8)
            for operation in ENTRY_POINTS:
                with self.subTest(operation=operation.__name__, shape=shape):
                    with self.assertRaises(InvalidImageError):
                        operation(image)

    def test_rejects_wrong_configuration_types(self) -> None:
        image = _document_image()
        for operation in OPERATIONS:
            with self.subTest(operation=operation.__name__):
                with self.assertRaises(InvalidConfigurationError):
                    operation(image, config="invalid")
        with self.assertRaises(InvalidConfigurationError):
            enhance_image(image, config={"preset": "clean"})

    def test_validate_rgb_image_and_non_contiguous_input(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.integers(0, 256, size=(40, 80, 3), dtype=np.uint8)
        view = base[:, ::2]
        self.assertFalse(view.flags["C_CONTIGUOUS"])
        validate_rgb_image(view)

        base_before = base.copy()
        output = self.run_checked(enhance_image, view, clean_config())
        self.assertEqual(output.shape, view.shape)
        np.testing.assert_array_equal(base, base_before)


class TestWhitenBackground(EnhancementTestCase):
    def test_whitens_paper_and_preserves_faint_and_thin_marks(self) -> None:
        image = _document_image()
        config = BackgroundWhiteningConfig(strength=1.0, background_scale=64)
        output = self.run_checked(whiten_background, image, config)

        paper_before = float(image[5:15, 5:20].mean())
        paper_after = float(output[5:15, 5:20].mean())
        self.assertGreater(paper_after, paper_before + 30.0)
        self.assertGreater(paper_after, 240.0)

        dark_mean = float(output[25:35, 30:70].mean())
        faint_mean = float(output[62:68, 30:110].mean())
        thin_line_mean = float(output[95, 20:140].mean())
        neighbor_paper_mean = float(output[89:93, 20:140].mean())

        self.assertLess(dark_mean, paper_after - 100.0)
        self.assertLess(faint_mean, paper_after - 15.0)
        self.assertGreater(faint_mean, dark_mean + 50.0)
        self.assertLess(thin_line_mean, neighbor_paper_mean - 20.0)

    def test_zero_strength_and_disabled_return_copy(self) -> None:
        image = _document_image()
        zero = self.run_checked(
            whiten_background,
            image,
            BackgroundWhiteningConfig(strength=0.0),
        )
        np.testing.assert_array_equal(zero, image)
        disabled = self.run_checked(
            whiten_background,
            image,
            BackgroundWhiteningConfig(enabled=False, strength=1.0),
        )
        np.testing.assert_array_equal(disabled, image)

    def test_strength_controls_whitening(self) -> None:
        image = _document_image()
        half = self.run_checked(
            whiten_background,
            image,
            BackgroundWhiteningConfig(strength=0.5, background_scale=64),
        )
        full = self.run_checked(
            whiten_background,
            image,
            BackgroundWhiteningConfig(strength=1.0, background_scale=64),
        )
        region = (slice(5, 15), slice(5, 20))
        original_mean = float(image[region].mean())
        half_mean = float(half[region].mean())
        full_mean = float(full[region].mean())
        self.assertLess(original_mean, half_mean)
        self.assertLess(half_mean, full_mean)


class TestCorrectIllumination(EnhancementTestCase):
    def test_flattens_shadow_gradient_and_keeps_text_dark(self) -> None:
        image = _uneven_lighting_image()
        config = IlluminationConfig(strength=1.0, background_scale=64)
        output = self.run_checked(correct_illumination, image, config)

        left = (slice(5, 20), slice(5, 25))
        right = (slice(5, 20), slice(155, 175))
        original_difference = abs(float(image[left].mean()) - float(image[right].mean()))
        corrected_difference = abs(float(output[left].mean()) - float(output[right].mean()))
        self.assertGreater(original_difference, 50.0)
        self.assertLess(corrected_difference, original_difference * 0.35)

        paper_mean = float(output[5:20, 20:160].mean())
        text_mean = float(output[35:45, 70:110].mean())
        self.assertLess(text_mean, paper_mean - 50.0)

    def test_uniform_image_is_unchanged(self) -> None:
        image = np.full((40, 60, 3), 180, dtype=np.uint8)
        output = self.run_checked(
            correct_illumination,
            image,
            IlluminationConfig(strength=1.0),
        )
        np.testing.assert_array_equal(output, image)

    def test_zero_strength_and_disabled_return_copy(self) -> None:
        image = _uneven_lighting_image()
        zero = self.run_checked(
            correct_illumination,
            image,
            IlluminationConfig(strength=0.0),
        )
        np.testing.assert_array_equal(zero, image)
        disabled = self.run_checked(
            correct_illumination,
            image,
            IlluminationConfig(enabled=False, strength=1.0),
        )
        np.testing.assert_array_equal(disabled, image)


class TestReduceNoise(EnhancementTestCase):
    def test_reduces_flat_noise_and_preserves_edge_contrast(self) -> None:
        image = _noisy_text_image()
        config = NoiseReductionConfig(strength=1.0)
        output = self.run_checked(reduce_noise, image, config)

        before_std = float(image[5:25, 5:115, 0].std())
        after_std = float(output[5:25, 5:115, 0].std())
        self.assertLess(after_std, before_std * 0.8)

        background_before = float(image[5:25, 35:85].mean())
        text_before = float(image[38:52, 40:80].mean())
        background_after = float(output[5:25, 35:85].mean())
        text_after = float(output[38:52, 40:80].mean())
        contrast_before = background_before - text_before
        contrast_after = background_after - text_after
        self.assertGreater(contrast_before, 100.0)
        self.assertGreater(contrast_after, contrast_before * 0.85)

    def test_zero_strength_and_disabled_return_copy(self) -> None:
        image = _noisy_text_image()
        zero = self.run_checked(
            reduce_noise,
            image,
            NoiseReductionConfig(strength=0.0),
        )
        np.testing.assert_array_equal(zero, image)
        disabled = self.run_checked(
            reduce_noise,
            image,
            NoiseReductionConfig(enabled=False, strength=1.0),
        )
        np.testing.assert_array_equal(disabled, image)

    def test_tiny_images_are_returned_as_copies(self) -> None:
        image = np.full((2, 8, 3), 123, dtype=np.uint8)
        output = self.run_checked(
            reduce_noise,
            image,
            NoiseReductionConfig(strength=1.0),
        )
        np.testing.assert_array_equal(output, image)


class TestEnhanceContrast(EnhancementTestCase):
    def test_increases_low_contrast_separation_and_keeps_gray_levels(self) -> None:
        image = _low_contrast_image()
        full = self.run_checked(
            enhance_contrast,
            image,
            ContrastConfig(strength=1.0),
        )
        half = self.run_checked(
            enhance_contrast,
            image,
            ContrastConfig(strength=0.5),
        )

        background = (slice(5, 15), slice(5, 115))
        dark = (slice(25, 35), slice(30, 80))
        middle = (slice(60, 67), slice(30, 80))
        original_separation = float(image[background].mean()) - float(image[dark].mean())
        full_separation = float(full[background].mean()) - float(full[dark].mean())
        half_separation = float(half[background].mean()) - float(half[dark].mean())

        self.assertGreater(original_separation, 20.0)
        self.assertGreater(full_separation, original_separation * 1.5)
        self.assertGreater(half_separation, original_separation)
        self.assertLess(half_separation, full_separation)

        dark_mean = float(full[dark].mean())
        middle_mean = float(full[middle].mean())
        background_mean = float(full[background].mean())
        self.assertLess(dark_mean, middle_mean)
        self.assertLess(middle_mean, background_mean)
        self.assertGreaterEqual(len(np.unique(full[..., 0])), 3)

    def test_stretch_is_monotonic_and_preserves_gradient_levels(self) -> None:
        ramp = np.linspace(80, 220, 128, dtype=np.uint8)
        image = np.tile(ramp[None, :, None], (40, 1, 3))
        output = self.run_checked(
            enhance_contrast,
            image,
            ContrastConfig(strength=1.0),
        )
        input_levels = len(np.unique(image[..., 0]))
        output_levels = len(np.unique(output[..., 0]))
        self.assertGreaterEqual(output_levels, int(input_levels * 0.8))
        row = output[20, :, 0].astype(int)
        self.assertTrue(np.all(np.diff(row) >= 0))

    def test_flat_images_are_not_amplified(self) -> None:
        uniform = np.full((40, 50, 3), 180, dtype=np.uint8)
        output = self.run_checked(
            enhance_contrast,
            uniform,
            ContrastConfig(strength=1.0),
        )
        np.testing.assert_array_equal(output, uniform)

        nearly_flat = np.full((40, 50, 3), 200, dtype=np.int16)
        pattern = np.array([-1, 0, 1], dtype=np.int16)
        nearly_flat += pattern[np.arange(40) % 3][:, None, None]
        nearly_flat = nearly_flat.astype(np.uint8)
        flat_output = self.run_checked(
            enhance_contrast,
            nearly_flat,
            ContrastConfig(strength=1.0),
        )
        np.testing.assert_array_equal(flat_output, nearly_flat)

    def test_zero_strength_and_disabled_return_copy(self) -> None:
        image = _low_contrast_image()
        zero = self.run_checked(
            enhance_contrast,
            image,
            ContrastConfig(strength=0.0),
        )
        np.testing.assert_array_equal(zero, image)
        disabled = self.run_checked(
            enhance_contrast,
            image,
            ContrastConfig(enabled=False, strength=1.0),
        )
        np.testing.assert_array_equal(disabled, image)


class TestSharpenText(EnhancementTestCase):
    def test_increases_edge_gradient_with_bounded_halos(self) -> None:
        image = _blurred_text_image()
        config = SharpeningConfig(
            strength=1.0,
            radius=1.2,
            threshold=2.0,
            max_overshoot=24.0,
        )
        output = self.run_checked(sharpen_text, image, config)

        before = image[45, :, 0].astype(int)
        after = output[45, :, 0].astype(int)
        gradient_before = int(np.abs(np.diff(before)).max())
        gradient_after = int(np.abs(np.diff(after)).max())
        self.assertGreater(gradient_after, gradient_before * 1.15)

        np.testing.assert_array_equal(output[5:15, 5:20], image[5:15, 5:20])
        self.assertLessEqual(int(output.max()), 210 + 24)
        self.assertGreaterEqual(int(output.min()), 60 - 24)

    def test_threshold_ignores_tiny_noise(self) -> None:
        rng = np.random.default_rng(19)
        noise = rng.integers(-1, 2, size=(50, 60, 3))
        image = (200 + noise).astype(np.uint8)
        output = self.run_checked(
            sharpen_text,
            image,
            SharpeningConfig(strength=1.0, threshold=2.0),
        )
        np.testing.assert_array_equal(output, image)

    def test_zero_strength_and_disabled_return_copy(self) -> None:
        image = _blurred_text_image()
        zero = self.run_checked(
            sharpen_text,
            image,
            SharpeningConfig(strength=0.0),
        )
        np.testing.assert_array_equal(zero, image)
        disabled = self.run_checked(
            sharpen_text,
            image,
            SharpeningConfig(enabled=False, strength=1.0),
        )
        np.testing.assert_array_equal(disabled, image)


class TestEdgeCases(EnhancementTestCase):
    def test_all_black_and_all_white_images(self) -> None:
        presets = (natural_config(), clean_config(), high_contrast_config())
        for value in (0, 255):
            image = np.full((24, 32, 3), value, dtype=np.uint8)
            for operation in OPERATIONS:
                with self.subTest(operation=operation.__name__, value=value):
                    output = self.run_checked(operation, image)
                    self.assertTrue(np.all(output == value))
            for preset in presets:
                with self.subTest(preset=preset, value=value):
                    output = self.run_checked(enhance_image, image, preset)
                    self.assertTrue(np.all(output == value))

    def test_tiny_and_single_pixel_images(self) -> None:
        rng = np.random.default_rng(31)
        shapes = [(1, 1, 3), (1, 12, 3), (12, 1, 3), (2, 2, 3), (3, 3, 3)]
        presets = (natural_config(), clean_config(), high_contrast_config())
        for shape in shapes:
            image = rng.integers(0, 256, size=shape, dtype=np.uint8)
            for operation in OPERATIONS:
                with self.subTest(shape=shape, operation=operation.__name__):
                    self.run_checked(operation, image)
            for preset in presets:
                with self.subTest(shape=shape, preset=preset):
                    self.run_checked(enhance_image, image, preset)

    def test_large_image_over_512_pixels(self) -> None:
        height, width = 600, 560
        base = np.linspace(158, 220, width, dtype=np.float32)[None, :, None]
        paper = np.repeat(base, height, axis=0)
        image = np.repeat(np.clip(np.rint(paper), 0, 255).astype(np.uint8), 3, axis=2)
        for row in range(80, 520, 60):
            image[row : row + 12, 60:500] = 30
        image[550:552, 40:520] = 120

        whitened = self.run_checked(whiten_background, image)
        region = (slice(10, 30), slice(10, 80))
        self.assertGreater(
            float(whitened[region].mean()),
            float(image[region].mean()),
        )
        for operation in OPERATIONS:
            with self.subTest(operation=operation.__name__):
                self.run_checked(operation, image)
        self.run_checked(enhance_image, image, clean_config())

    def test_sparse_text_page_background_is_not_crushed(self) -> None:
        page = np.full((300, 400, 3), 220, dtype=np.uint8)
        page[100:102, 40:120] = 40
        page[200:201, 50:90] = 90
        paper_mask = page.mean(axis=2) > 180
        ink_mask = ~paper_mask
        original_paper_mean = float(page[paper_mask].mean())

        for preset in (natural_config(), clean_config(), high_contrast_config()):
            with self.subTest(preset_name=str(preset.contrast.strength)):
                output = self.run_checked(enhance_image, page, preset)
                paper_mean = float(output[paper_mask].mean())
                ink_mean = float(output[ink_mask].mean())
                self.assertGreater(paper_mean, 180.0)
                self.assertGreaterEqual(paper_mean, original_paper_mean - 1.0)
                self.assertLess(ink_mean, paper_mean - 40.0)

        contrast_output = self.run_checked(
            enhance_contrast,
            page,
            ContrastConfig(strength=1.0),
        )
        contrast_paper = float(contrast_output[paper_mask].mean())
        contrast_ink = float(contrast_output[ink_mask].mean())
        self.assertGreater(contrast_paper, 180.0)
        self.assertLess(contrast_ink, contrast_paper - 40.0)

    def test_uniform_colour_and_grayscale_documents(self) -> None:
        grayscale = _document_image()
        for preset in (natural_config(), clean_config(), high_contrast_config()):
            with self.subTest(preset=preset):
                output = self.run_checked(enhance_image, grayscale, preset)
                np.testing.assert_array_equal(output[..., 0], output[..., 1])
                np.testing.assert_array_equal(output[..., 0], output[..., 2])


class TestConfigsAndPresets(EnhancementTestCase):
    def test_presets_via_enum_and_string_names(self) -> None:
        cases = [
            (Preset.NATURAL, natural_config()),
            ("natural", natural_config()),
            (" Natural ", natural_config()),
            ("NATURAL", natural_config()),
            (Preset.CLEAN, clean_config()),
            ("clean", clean_config()),
            (" CLEAN ", clean_config()),
            (Preset.HIGH_CONTRAST, high_contrast_config()),
            ("high_contrast", high_contrast_config()),
            ("high contrast", high_contrast_config()),
            ("high-contrast", high_contrast_config()),
            ("HIGH_CONTRAST", high_contrast_config()),
        ]
        for name, expected in cases:
            with self.subTest(name=name):
                actual = preset_config(name)
                self.assertEqual(actual, expected)
                self.assertIsInstance(actual, EnhancementConfig)
                for field_name in CONFIG_FIELDS:
                    self.assertTrue(getattr(actual, field_name).enabled)

        self.assertEqual(EnhancementConfig.natural(), natural_config())
        self.assertEqual(EnhancementConfig.clean(), clean_config())
        self.assertEqual(EnhancementConfig.high_contrast(), high_contrast_config())
        disabled = EnhancementConfig.disabled()
        for field_name in CONFIG_FIELDS:
            self.assertFalse(getattr(disabled, field_name).enabled)

    def test_preset_strengths_and_fresh_instances(self) -> None:
        natural = natural_config()
        clean = clean_config()
        high = high_contrast_config()
        for field_name in ("illumination", "background_whitening", "contrast", "sharpening"):
            with self.subTest(field=field_name):
                natural_strength = getattr(natural, field_name).strength
                clean_strength = getattr(clean, field_name).strength
                high_strength = getattr(high, field_name).strength
                self.assertLess(natural_strength, clean_strength)
                self.assertLess(clean_strength, high_strength)

        self.assertIsNot(natural_config(), natural_config())
        self.assertIsNot(clean_config(), clean_config())
        self.assertIsNot(high_contrast_config(), high_contrast_config())
        self.assertNotEqual(natural, clean)
        self.assertNotEqual(clean, high)

    def test_invalid_preset_names_are_rejected(self) -> None:
        invalid_names = [
            "unknown",
            "",
            "   ",
            "natural_extra",
            "medium",
            None,
            42,
            ["clean"],
            object(),
        ]
        for name in invalid_names:
            with self.subTest(name=name):
                with self.assertRaises(InvalidConfigurationError):
                    preset_config(name)

    def test_invalid_configuration_values_are_rejected(self) -> None:
        invalid_factories = {
            "enabled not bool": lambda: IlluminationConfig(enabled=1),
            "strength above one": lambda: IlluminationConfig(strength=1.01),
            "strength below zero": lambda: IlluminationConfig(strength=-0.01),
            "strength nan": lambda: IlluminationConfig(strength=float("nan")),
            "strength inf": lambda: IlluminationConfig(strength=float("inf")),
            "strength bool": lambda: IlluminationConfig(strength=True),
            "strength string": lambda: IlluminationConfig(strength="0.5"),
            "scale too small": lambda: IlluminationConfig(background_scale=7),
            "scale float": lambda: IlluminationConfig(background_scale=12.5),
            "scale bool": lambda: BackgroundWhiteningConfig(background_scale=True),
            "whitening strength": lambda: BackgroundWhiteningConfig(strength=2.0),
            "diameter zero": lambda: NoiseReductionConfig(diameter=0),
            "diameter float": lambda: NoiseReductionConfig(diameter=5.5),
            "sigma colour zero": lambda: NoiseReductionConfig(sigma_color=0),
            "sigma space negative": lambda: NoiseReductionConfig(sigma_space=-1),
            "percentile order": lambda: ContrastConfig(
                lower_percentile=90, upper_percentile=10
            ),
            "percentile equal": lambda: ContrastConfig(
                lower_percentile=50, upper_percentile=50
            ),
            "percentile above 100": lambda: ContrastConfig(upper_percentile=101),
            "percentile below zero": lambda: ContrastConfig(lower_percentile=-1),
            "min range negative": lambda: ContrastConfig(min_range=-0.1),
            "radius zero": lambda: SharpeningConfig(radius=0),
            "radius negative": lambda: SharpeningConfig(radius=-1),
            "threshold negative": lambda: SharpeningConfig(threshold=-0.1),
            "overshoot negative": lambda: SharpeningConfig(max_overshoot=-1),
            "wrong component none": lambda: EnhancementConfig(sharpening=None),
            "wrong component dict": lambda: EnhancementConfig(
                contrast={"enabled": False}
            ),
        }
        for label, factory in invalid_factories.items():
            with self.subTest(case=label):
                with self.assertRaises(InvalidConfigurationError):
                    factory()

    def test_configs_are_frozen_and_support_replace(self) -> None:
        config = clean_config()
        with self.assertRaises(FrozenInstanceError):
            config.contrast = ContrastConfig(strength=1.0)
        with self.assertRaises(FrozenInstanceError):
            config.contrast.strength = 0.9

        adjusted = replace(
            config,
            contrast=replace(config.contrast, strength=0.9),
        )
        self.assertEqual(adjusted.contrast.strength, 0.9)
        self.assertEqual(config.contrast.strength, clean_config().contrast.strength)
        self.assertNotEqual(adjusted, config)

    def test_individual_pipeline_steps_can_be_toggled(self) -> None:
        cases = {
            "illumination": (correct_illumination, _uneven_lighting_image()),
            "background_whitening": (whiten_background, _document_image()),
            "noise_reduction": (reduce_noise, _noisy_text_image()),
            "contrast": (enhance_contrast, _low_contrast_image()),
            "sharpening": (sharpen_text, _blurred_text_image()),
        }
        base = clean_config()

        for active_field, (operation, image) in cases.items():
            with self.subTest(active=active_field):
                only_kwargs = {
                    field_name: replace(
                        getattr(base, field_name),
                        enabled=(field_name == active_field),
                    )
                    for field_name in CONFIG_FIELDS
                }
                only_config = replace(base, **only_kwargs)
                expected = operation(image, getattr(only_config, active_field))
                actual = self.run_checked(enhance_image, image, only_config)
                np.testing.assert_array_equal(actual, expected)
                self.assertFalse(
                    np.array_equal(actual, image),
                    f"{active_field} step had no effect on its test image",
                )

        all_disabled = EnhancementConfig.disabled()
        image = _document_image()
        disabled_output = self.run_checked(enhance_image, image, all_disabled)
        np.testing.assert_array_equal(disabled_output, image)

        for disabled_field in CONFIG_FIELDS:
            with self.subTest(disabled=disabled_field):
                without_step = replace(
                    base,
                    **{
                        disabled_field: replace(
                            getattr(base, disabled_field), enabled=False
                        )
                    },
                )
                self.run_checked(
                    enhance_image,
                    cases[disabled_field][1],
                    without_step,
                )


class TestRgbHandling(EnhancementTestCase):
    def test_colour_marks_keep_channel_order_after_enhancement(self) -> None:
        image = np.full((120, 160, 3), 215, dtype=np.uint8)
        image[8:16, 20:140] = (20, 20, 20)
        image[20:50, 20:60] = (200, 30, 30)
        image[65:95, 90:140] = (30, 30, 200)
        image[100:102, 10:150] = (30, 150, 40)

        for config in (clean_config(), high_contrast_config()):
            with self.subTest(strength=config.contrast.strength):
                output = self.run_checked(enhance_image, image, config)
                red = output[35, 40]
                blue = output[80, 115]
                green = output[100, 80]
                self.assertGreater(int(red[0]), int(red[1]))
                self.assertGreater(int(red[0]), int(red[2]))
                self.assertGreater(int(blue[2]), int(blue[0]))
                self.assertGreater(int(blue[2]), int(blue[1]))
                self.assertGreater(int(green[1]), int(green[0]))
                self.assertGreater(int(green[1]), int(green[2]))


if __name__ == "__main__":
    unittest.main()
