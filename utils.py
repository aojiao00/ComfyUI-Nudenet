import math

from typing_extensions import TypedDict
from onnxruntime import InferenceSession
import numpy as np
import cv2


CENSOR_SHAPES = [
    "方形",
    "圆形",
    "棱形",
    "心形",
    "三角形",
    "倒三角形",
]
DEFAULT_CENSOR_SHAPE = CENSOR_SHAPES[0]
CENSOR_SCALES = ["%.1f" % (step / 10.0) for step in range(1, 41)]
DEFAULT_CENSOR_SCALE = "1.0"
_LEGACY_CENSOR_SHAPE_LABELS = {
    "%s像素" % shape: shape for shape in CENSOR_SHAPES
}


def normalize_censor_shape(censor_shape: str) -> str:
    """Accept the old "*像素" values as aliases of the region shapes."""
    if not isinstance(censor_shape, str):
        return DEFAULT_CENSOR_SHAPE
    censor_shape = _LEGACY_CENSOR_SHAPE_LABELS.get(censor_shape, censor_shape)
    return censor_shape if censor_shape in CENSOR_SHAPES else DEFAULT_CENSOR_SHAPE


def normalize_censor_scale(censor_scale) -> float:
    """Convert the combo value to a scale factor clamped to the allowed range."""
    try:
        scale = float(censor_scale)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(scale):
        return 1.0
    return min(4.0, max(0.1, scale))


class ModelLoader(TypedDict):
    session: InferenceSession
    input_width: int
    input_height: int
    input_name: str
    num_classes: int
    class_names: dict


def _heart_mask(
    width: int,
    height: int,
    offset_x: int = 0,
    offset_y: int = 0,
    out_width: int = None,
    out_height: int = None,
) -> np.ndarray:
    """Rasterize a heart that fills a width x height region, cropped to the visible part."""
    if out_width is None:
        out_width = width
    if out_height is None:
        out_height = height
    supersample = 4 if max(out_width, out_height) <= 32 else 1
    mask = np.zeros((out_height * supersample, out_width * supersample), dtype=np.uint8)
    t = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    hx = 16.0 * np.sin(t) ** 3
    hy = (
        13.0 * np.cos(t)
        - 5.0 * np.cos(2.0 * t)
        - 2.0 * np.cos(3.0 * t)
        - np.cos(4.0 * t)
    )
    px = (hx - hx.min()) / (hx.max() - hx.min()) * (width - 1)
    py = (hy.max() - hy) / (hy.max() - hy.min()) * (height - 1)
    px = (px - offset_x) * supersample
    py = (py - offset_y) * supersample
    points = np.round(np.stack((px, py), axis=1)).astype(np.int32)
    cv2.fillPoly(mask, [points], 1)
    mask = mask.astype(bool)
    if supersample > 1:
        mask = (
            cv2.resize(
                mask.astype(np.float32),
                (out_width, out_height),
                interpolation=cv2.INTER_AREA,
            )
            > 0.5
        )
    return mask


def censor_shape_mask(
    censor_shape: str,
    width: int,
    height: int,
    offset_x: int = 0,
    offset_y: int = 0,
    out_width: int = None,
    out_height: int = None,
):
    """Return the visible boolean mask of a censored region, or None for full square.

    ``width``/``height`` describe the full (possibly scaled) censor box, while
    ``offset_x``/``offset_y`` and ``out_width``/``out_height`` select the part
    that lies inside the image.  Building only the visible crop keeps large
    scale factors from allocating huge masks.
    """
    censor_shape = normalize_censor_shape(censor_shape)
    if out_width is None:
        out_width = width
    if out_height is None:
        out_height = height
    if (
        censor_shape == DEFAULT_CENSOR_SHAPE
        or width < 1
        or height < 1
        or out_width < 1
        or out_height < 1
    ):
        return None

    # Small masks are drawn at 4x resolution and downsampled so circles/hearts
    # still read as shapes instead of collapsing into a square.
    supersample = 4 if max(out_width, out_height) <= 32 else 1
    if censor_shape == "心形":
        return _heart_mask(
            width,
            height,
            offset_x=offset_x,
            offset_y=offset_y,
            out_width=out_width,
            out_height=out_height,
        )
    if supersample > 1:
        xs = (
            offset_x
            + (np.arange(out_width * supersample, dtype=np.float32) + 0.5)
            / supersample
        ) / width
        ys = (
            offset_y
            + (np.arange(out_height * supersample, dtype=np.float32) + 0.5)
            / supersample
        ) / height
    else:
        xs = (offset_x + np.arange(out_width, dtype=np.float32) + 0.5) / width
        ys = (offset_y + np.arange(out_height, dtype=np.float32) + 0.5) / height
    x, y = np.meshgrid(xs, ys)
    if censor_shape == "圆形":
        mask = (x - 0.5) ** 2 + (y - 0.5) ** 2 <= 0.25
    elif censor_shape == "棱形":
        mask = np.abs(x - 0.5) + np.abs(y - 0.5) <= 0.5
    elif censor_shape == "三角形":
        mask = np.abs(x - 0.5) <= y * 0.5
    else:  # 倒三角形
        mask = np.abs(x - 0.5) <= (1.0 - y) * 0.5
    if supersample > 1:
        mask = cv2.resize(
            mask.astype(np.float32), (out_width, out_height), interpolation=cv2.INTER_AREA
        ) > 0.5
    return mask


def pixelate(
    image: np.ndarray,
    blocks: int = 3,
) -> np.ndarray:
    (h, w) = image.shape[:2]
    blocks = max(1, int(blocks))
    x_steps = np.linspace(0, w, blocks + 1, dtype="int")
    y_steps = np.linspace(0, h, blocks + 1, dtype="int")

    for i in range(1, len(y_steps)):
        for j in range(1, len(x_steps)):
            start_x = x_steps[j - 1]
            start_y = y_steps[i - 1]
            end_x = x_steps[j]
            end_y = y_steps[i]

            roi = image[start_y:end_y, start_x:end_x]
            if roi.size == 0:
                continue
            mean_color = np.mean(roi, axis=(0, 1))
            roi[...] = mean_color

    return image


def overlay(background, foreground, alpha_mask, x_offset=None, y_offset=None, overlay_strength=3.0):
    if background.dtype != np.float32:
        background = background.astype(np.float32)
    if foreground.dtype != np.float32:
        foreground = foreground.astype(np.float32)

    bg_h, bg_w, bg_channels = background.shape
    fg_h, fg_w, fg_channels = foreground.shape

    if bg_channels != 3 and bg_channels != 4:
        return background

    if fg_channels < 4:
        foreground = cv2.cvtColor(foreground, cv2.COLOR_RGB2RGBA)

    fg_h, fg_w, fg_channels = foreground.shape

    if x_offset is None:
        x_offset = (bg_w - fg_w) // 2
    if y_offset is None:
        y_offset = (bg_h - fg_h) // 2

    w = min(fg_w, bg_w, fg_w + x_offset, bg_w - x_offset)
    h = min(fg_h, bg_h, fg_h + y_offset, bg_h - y_offset)

    if w < 1 or h < 1:
        return background

    bg_x = max(0, x_offset)
    bg_y = max(0, y_offset)
    fg_x = max(0, -x_offset)
    fg_y = max(0, -y_offset)

    foreground = foreground[fg_y : fg_y + h, fg_x : fg_x + w]
    background_subsection = background[bg_y : bg_y + h, bg_x : bg_x + w, :3]

    foreground_colors = foreground[:, :, :3]
    alpha_mask = alpha_mask[fg_y : fg_y + h, fg_x : fg_x + w, np.newaxis]

    composite = background_subsection * (
        alpha_mask * overlay_strength
    ) + foreground_colors * ((1 - alpha_mask) * overlay_strength)

    background[bg_y : bg_y + h, bg_x : bg_x + w, :3] = composite

    return background
