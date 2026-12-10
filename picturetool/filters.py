"""Image filters shared by the viewer and JSON sidecars.

Histogram equalization and Otsu share a 16-bit budget of 65,536 histogram
bins. Integer images use exact bins when their intensity range fits.
Wide-range 32-bit images and floating-point images use 65,536 evenly spaced
bins. This bounds histogram memory while retaining input samples at full
precision for binning.
"""

from typing import Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps

MAX_HISTOGRAM_BINS = 65_536


def is_high_bit_grayscale(mode: str) -> bool:
    return mode in ("I", "F") or mode.startswith("I;16")


def invert(image: Image.Image) -> Image.Image:
    if image.mode == "I" or image.mode.startswith("I;16"):
        return Image.fromarray(np.bitwise_not(np.asarray(image)))
    if image.mode == "F":
        samples = np.asarray(image)
        low, high = samples.min().item(), samples.max().item()
        if not (np.isfinite(low) and np.isfinite(high)):
            raise ValueError("Inversion requires finite floating-point samples")
        # Reflect float samples across their observed range.
        inverted = np.subtract(low + high, samples, dtype=np.float64)
        return Image.fromarray(inverted.astype(samples.dtype))
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        result = ImageOps.invert(rgba.convert("RGB"))
        result.putalpha(rgba.getchannel("A"))
        return result
    return ImageOps.invert(image if image.mode in ("L", "RGB") else image.convert("RGB"))


def grayscale(image: Image.Image) -> Image.Image:
    if image.mode == "L" or is_high_bit_grayscale(image.mode):
        return image
    return ImageOps.grayscale(image)


def autocontrast(image: Image.Image) -> Image.Image:
    if not is_high_bit_grayscale(image.mode):
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            alpha = rgba.getchannel("A")
            result = ImageOps.autocontrast(rgba.convert("RGB"), mask=alpha)
            result.putalpha(alpha)
            return result
        if image.mode == "1":
            image = image.convert("L")
        elif image.mode not in ("L", "RGB"):
            image = image.convert("RGB")
        return ImageOps.autocontrast(image)

    samples = np.asarray(image)
    low, high = samples.min().item(), samples.max().item()
    if not (np.isfinite(low) and np.isfinite(high)):
        raise ValueError("Autocontrast requires finite grayscale values")
    if low == high:
        return image.copy()

    values = samples.astype(np.float64)
    values -= low
    values /= high - low
    if samples.dtype.kind in "iu":
        limits = np.iinfo(samples.dtype)
        values *= limits.max - limits.min
        values += limits.min
        np.rint(values, out=values)
    return Image.fromarray(values.astype(samples.dtype))


def grayscale_preview(image: Image.Image) -> Image.Image:
    samples = np.asarray(image)
    if image.mode.startswith("I;16"):
        return Image.fromarray((samples >> 8).astype(np.uint8))

    low, high = samples.min().item(), samples.max().item()
    if low == high or not (np.isfinite(low) and np.isfinite(high)):
        return image.convert("L")
    scaled = (samples.astype(np.float64) - low) * (255.0 / (high - low))
    return Image.fromarray(scaled.round().astype(np.uint8))


def _grayscale_samples(image: Image.Image) -> np.ndarray:
    return np.asarray(grayscale(image))


def _grayscale_histogram(samples: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    low, high = samples.min().item(), samples.max().item()
    if samples.dtype.kind in "iu" and high - low < MAX_HISTOGRAM_BINS:
        counts = np.bincount(samples.ravel().astype(np.intp) - low)
        return counts, np.arange(low, high + 1, dtype=np.float64)
    counts, edges = np.histogram(samples.astype(np.float64, copy=False), bins=MAX_HISTOGRAM_BINS)
    return counts, (edges[:-1] + edges[1:]) / 2


def equalize_histogram(image: Image.Image) -> Image.Image:
    from skimage.exposure import equalize_hist

    samples = _grayscale_samples(image)
    low, high = samples.min().item(), samples.max().item()
    if low == high:
        return Image.fromarray(samples)
    if samples.dtype.kind not in "iu" or high - low >= MAX_HISTOGRAM_BINS:
        # scikit-image honors the bin limit for floating-point samples.
        samples = samples.astype(np.float64, copy=False)
    return Image.fromarray((equalize_hist(samples, nbins=MAX_HISTOGRAM_BINS) * 255).round().astype(np.uint8))


def otsu_threshold(image: Image.Image) -> Image.Image:
    from skimage.filters import threshold_otsu

    samples = _grayscale_samples(image)
    counts, centers = _grayscale_histogram(samples)
    if np.count_nonzero(counts) == 1:
        return Image.new("L", image.size)

    cutoff = threshold_otsu(hist=(counts, centers))
    split = np.searchsorted(centers, cutoff)
    # The bin boundary also classifies samples between centers in floating-point images.
    threshold = (centers[split] + centers[split + 1]) / 2
    return Image.fromarray((samples >= threshold).astype(np.uint8) * 255)


def despeckle(image: Image.Image) -> Image.Image:
    if is_high_bit_grayscale(image.mode):
        from scipy.ndimage import median_filter

        return Image.fromarray(median_filter(np.asarray(image), size=3, mode="nearest"))

    median = ImageFilter.MedianFilter()
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        result = rgba.convert("RGB").filter(median)
        result.putalpha(rgba.getchannel("A"))
        return result
    return (image if image.mode in ("L", "RGB") else image.convert("RGB")).filter(median)


def _clahe(samples: np.ndarray) -> np.ndarray:
    from skimage.exposure import equalize_adapthist

    height, width = samples.shape
    tile_size = (max(8, height // 8), max(8, width // 8))
    equalized = equalize_adapthist(samples, kernel_size=tile_size, clip_limit=0.01, nbins=256)
    return (equalized * 255).round().astype(np.uint8)


def local_contrast(image: Image.Image) -> Image.Image:
    if image.mode in ("1", "L") or is_high_bit_grayscale(image.mode):
        samples = _grayscale_samples(image)
        low, high = samples.min().item(), samples.max().item()
        if low == high:
            return image.copy()
        if samples.dtype.kind != "u":
            if not (np.isfinite(low) and np.isfinite(high)):
                raise ValueError("CLAHE requires finite grayscale values")
            # scikit-image accepts unsigned samples or floats normalized to the image range.
            samples = (samples.astype(np.float64) - low) / (high - low)
        return Image.fromarray(_clahe(samples))

    rgba = image.convert("RGBA") if "A" in image.getbands() or "transparency" in image.info else None
    rgb = image.convert("RGB")
    hue, saturation, value = rgb.convert("HSV").split()
    samples = np.asarray(value)
    if samples.min() == samples.max():
        return image.copy()
    value = Image.fromarray(_clahe(samples))
    result = Image.merge("HSV", (hue, saturation, value)).convert("RGB")
    if rgba is not None:
        result.putalpha(rgba.getchannel("A"))
    return result


def sauvola_threshold(image: Image.Image) -> Image.Image:
    from skimage.filters import threshold_sauvola

    samples = _grayscale_samples(image)
    short_side = min(samples.shape)
    window = min(max(15, short_side // 64 | 1), (short_side - 1) // 2 * 2 + 1)
    values = samples.astype(np.float64)
    if samples.dtype.kind == "u":
        half_range = np.iinfo(samples.dtype).max / 2
    else:
        low, high = samples.min().item(), samples.max().item()
        half_range = (high - low) / 2 or 1
        # The threshold scales the local mean, so a sample offset would change the result.
        values -= low
    threshold = threshold_sauvola(values, window_size=window, k=0.2, r=half_range)
    return Image.fromarray((values > threshold).astype(np.uint8) * 255)


def li_threshold(image: Image.Image) -> Image.Image:
    from skimage.filters import threshold_li

    samples = _grayscale_samples(image)
    if samples.dtype.kind in "iu" and samples.max().item() - samples.min().item() > 65535:
        # Wide integer ranges can create oversized histograms inside scikit-image.
        samples = samples.astype(np.float64)
    return Image.fromarray((samples > threshold_li(samples)).astype(np.uint8) * 255)
