const WORK = 96;
const LIMIT = 1000;

function grayscale(bitmap) {
  const scale = Math.min(1, LIMIT / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.fillStyle = "#fff";
  context.fillRect(0, 0, width, height);
  context.drawImage(bitmap, 0, 0, width, height);
  const { data } = context.getImageData(0, 0, width, height);
  const gray = new Float32Array(width * height);
  for (let i = 0; i < gray.length; i++) {
    gray[i] = (0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]) / 255;
  }
  return { data: gray, width, height };
}

function median(values) {
  const sorted = Float32Array.from(values).sort();
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function extractInk({ data, width, height }) {
  const border = [];
  for (let x = 0; x < width; x++) border.push(data[x], data[(height - 1) * width + x]);
  for (let y = 0; y < height; y++) border.push(data[y * width], data[y * width + width - 1]);
  const invert = border.reduce((sum, value) => sum + value, 0) / border.length > 0.5;
  const pixels = invert ? data.map((value) => 1 - value) : data;
  const background = median(invert ? border.map((value) => 1 - value) : border);
  const contrast = pixels.reduce((peak, value) => Math.max(peak, value), 0) - background;
  const ink = new Float32Array(pixels.length);
  if (contrast < 0.1) return { data: ink, width, height };
  for (let i = 0; i < ink.length; i++) {
    const value = Math.min(Math.max((pixels[i] - background) / contrast, 0), 1);
    ink[i] = value < 0.15 ? 0 : value;
  }
  return { data: ink, width, height };
}

function cropToInk({ data, width, height }, threshold = 0.3) {
  let top = height;
  let bottom = -1;
  let left = width;
  let right = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (data[y * width + x] > threshold) {
        top = Math.min(top, y);
        bottom = Math.max(bottom, y);
        left = Math.min(left, x);
        right = Math.max(right, x);
      }
    }
  }
  if (bottom < 0) return null;
  const w = right - left + 1;
  const h = bottom - top + 1;
  const crop = new Float32Array(w * h);
  for (let y = 0; y < h; y++) crop.set(data.subarray((top + y) * width + left, (top + y) * width + left + w), y * w);
  return { data: crop, width: w, height: h };
}

function resample(source, size, side) {
  const result = new Float32Array(side * side);
  const ratio = size / side;
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < side; x++) {
      let value;
      if (ratio >= 1) {
        const y0 = Math.floor(y * ratio);
        const x0 = Math.floor(x * ratio);
        const y1 = Math.max(y0 + 1, Math.floor((y + 1) * ratio));
        const x1 = Math.max(x0 + 1, Math.floor((x + 1) * ratio));
        let sum = 0;
        for (let sy = y0; sy < y1; sy++) for (let sx = x0; sx < x1; sx++) sum += source[sy * size + sx];
        value = sum / ((y1 - y0) * (x1 - x0));
      } else {
        const sy = Math.min(Math.max((y + 0.5) * ratio - 0.5, 0), size - 1);
        const sx = Math.min(Math.max((x + 0.5) * ratio - 0.5, 0), size - 1);
        const y0 = Math.floor(sy);
        const x0 = Math.floor(sx);
        const y1 = Math.min(y0 + 1, size - 1);
        const x1 = Math.min(x0 + 1, size - 1);
        const fy = sy - y0;
        const fx = sx - x0;
        const top = source[y0 * size + x0] * (1 - fx) + source[y0 * size + x1] * fx;
        const bottom = source[y1 * size + x0] * (1 - fx) + source[y1 * size + x1] * fx;
        value = top * (1 - fy) + bottom * fy;
      }
      result[y * side + x] = value;
    }
  }
  return result;
}

function fitSquare({ data, width, height }, side) {
  const size = Math.max(width, height);
  const square = new Float32Array(size * size);
  const top = (size - height) >> 1;
  const left = (size - width) >> 1;
  for (let y = 0; y < height; y++) square.set(data.subarray(y * width, (y + 1) * width), (top + y) * size + left);
  const result = resample(square, size, side);
  const peak = result.reduce((max, value) => Math.max(max, value), 0);
  if (peak > 0) for (let i = 0; i < result.length; i++) result[i] /= peak;
  return { data: result, width: side, height: side };
}

function strokeWidth({ data, width, height }) {
  const ink = (x, y) => x >= 0 && y >= 0 && x < width && y < height && data[y * width + x] > 0.5;
  let area = 0;
  let edges = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (!ink(x, y)) continue;
      area++;
      if (!(ink(x - 1, y) && ink(x + 1, y) && ink(x, y - 1) && ink(x, y + 1))) edges++;
    }
  }
  return (2 * area) / Math.max(edges, 1);
}

function maxFilter(data, width, height, radius, horizontal) {
  const result = new Float32Array(data.length);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let best = 0;
      for (let d = -radius; d <= radius; d++) {
        const sx = horizontal ? x + d : x;
        const sy = horizontal ? y : y + d;
        if (sx >= 0 && sy >= 0 && sx < width && sy < height) best = Math.max(best, data[sy * width + sx]);
      }
      result[y * width + x] = best;
    }
  }
  return result;
}

function thicken(image, target) {
  const width = strokeWidth(image);
  if (width >= target - 1) return image;
  const size = Math.round(target - width) | 1;
  const padded = image.width + 2 * size;
  const data = new Float32Array(padded * padded);
  for (let y = 0; y < image.height; y++) {
    data.set(image.data.subarray(y * image.width, (y + 1) * image.width), (y + size) * padded + size);
  }
  const radius = size >> 1;
  const rows = maxFilter(data, padded, padded, radius, true);
  return { data: maxFilter(rows, padded, padded, radius, false), width: padded, height: padded };
}

export function photoPixels(bitmap, { size, box, stroke }) {
  const ink = cropToInk(extractInk(grayscale(bitmap)));
  if (!ink) return null;
  const work = thicken(fitSquare(ink, WORK), (stroke * WORK) / box);
  const character = fitSquare(cropToInk(work), box);
  const pixels = new Float32Array(size * size);
  const offset = (size - box) >> 1;
  for (let y = 0; y < box; y++) {
    pixels.set(character.data.subarray(y * box, (y + 1) * box), (y + offset) * size + offset);
  }
  return pixels;
}
