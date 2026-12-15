import numpy as np
from PIL import Image, ImageFilter

SIZE = 28
BOX = 24
STROKE = 2.9


def extract_ink(image):
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if border.mean() > 0.5:
        gray = 1 - gray
        border = 1 - border
    background = np.median(border)
    contrast = gray.max() - background
    if contrast < 0.1:
        return np.zeros_like(gray)
    ink = np.clip((gray - background) / contrast, 0, 1)
    ink[ink < 0.15] = 0
    return ink


def crop_to_ink(ink, threshold=0.3):
    mask = ink > threshold
    if not mask.any():
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return ink[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def fit_square(ink, side):
    height, width = ink.shape
    square = np.zeros((max(height, width),) * 2, dtype=np.float32)
    top = (square.shape[0] - height) // 2
    left = (square.shape[1] - width) // 2
    square[top : top + height, left : left + width] = ink
    image = Image.fromarray((square * 255).astype(np.uint8)).resize((side, side), Image.LANCZOS)
    result = np.asarray(image, dtype=np.float32) / 255
    return result / result.max() if result.max() > 0 else result


def stroke_width(mask):
    padded = np.pad(mask, 1)
    inner = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    edges = mask & ~inner
    return 2 * mask.sum() / max(edges.sum(), 1)


def thicken(ink, target):
    width = stroke_width(ink > 0.5)
    if width >= target - 1:
        return ink
    size = int(round(target - width)) | 1
    padded = np.pad(ink, size)
    image = Image.fromarray((padded * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(size))
    return np.asarray(image, dtype=np.float32) / 255


def to_emnist(image, size=SIZE, box=BOX, stroke=STROKE, work=96):
    ink = crop_to_ink(extract_ink(image))
    if ink is None:
        return np.zeros((size, size), dtype=np.float32)
    ink = thicken(fit_square(ink, work), stroke * work / box)
    ink = fit_square(crop_to_ink(ink), box)
    result = np.zeros((size, size), dtype=np.float32)
    offset = (size - box) // 2
    result[offset : offset + box, offset : offset + box] = ink
    return result
