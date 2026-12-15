const ops = {
  conv(x, [channels, height, width], { out, kernel, padding, weight, bias }) {
    const h = height + 2 * padding - kernel + 1;
    const w = width + 2 * padding - kernel + 1;
    const y = new Float32Array(out * h * w);
    for (let o = 0; o < out; o++) {
      const plane = y.subarray(o * h * w, (o + 1) * h * w);
      plane.fill(bias[o]);
      for (let c = 0; c < channels; c++) {
        const source = c * height * width;
        for (let ky = 0; ky < kernel; ky++) {
          const dy = ky - padding;
          const rowStart = Math.max(0, -dy);
          const rowEnd = Math.min(h, height - dy);
          for (let kx = 0; kx < kernel; kx++) {
            const dx = kx - padding;
            const colStart = Math.max(0, -dx);
            const colEnd = Math.min(w, width - dx);
            const k = weight[((o * channels + c) * kernel + ky) * kernel + kx];
            for (let row = rowStart; row < rowEnd; row++) {
              const from = source + (row + dy) * width + dx;
              const to = row * w;
              for (let col = colStart; col < colEnd; col++) plane[to + col] += k * x[from + col];
            }
          }
        }
      }
    }
    return [y, [out, h, w]];
  },

  maxpool(x, [channels, height, width], { size }) {
    const h = Math.floor(height / size);
    const w = Math.floor(width / size);
    const y = new Float32Array(channels * h * w);
    for (let c = 0; c < channels; c++) {
      for (let row = 0; row < h; row++) {
        for (let col = 0; col < w; col++) {
          let best = -Infinity;
          for (let dy = 0; dy < size; dy++) {
            const offset = (c * height + row * size + dy) * width + col * size;
            for (let dx = 0; dx < size; dx++) best = Math.max(best, x[offset + dx]);
          }
          y[(c * h + row) * w + col] = best;
        }
      }
    }
    return [y, [channels, h, w]];
  },

  flatten(x) {
    return [x, [x.length]];
  },

  dense(x, shape, { in: inputs, out, weight, bias }) {
    const y = new Float32Array(out);
    for (let o = 0; o < out; o++) {
      let sum = bias[o];
      const row = o * inputs;
      for (let i = 0; i < inputs; i++) sum += weight[row + i] * x[i];
      y[o] = sum;
    }
    return [y, [out]];
  },
};

async function download(url, onProgress) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} returned ${response.status}`);
  if (!onProgress || !response.body) return response.arrayBuffer();
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(received);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes.buffer;
}

export class CharNet {
  constructor(manifest, buffer) {
    this.classes = manifest.classes;
    this.mean = manifest.mean;
    this.std = manifest.std;
    this.input = manifest.input;
    this.metrics = manifest.metrics ?? {};
    this.bytes = buffer.byteLength;
    this.layers = manifest.layers.map((layer) => ({
      ...layer,
      weight: layer.weight && new Float32Array(buffer, layer.weight.offset, layer.weight.length),
      bias: layer.bias && new Float32Array(buffer, layer.bias.offset, layer.bias.length),
    }));
  }

  static async load(url, onProgress) {
    const base = new URL(url, document.baseURI);
    const response = await fetch(base);
    if (!response.ok) throw new Error(`${base} returned ${response.status}`);
    const manifest = await response.json();
    const buffer = await download(new URL(manifest.weights, base), onProgress);
    return new CharNet(manifest, buffer);
  }

  logits(pixels) {
    let x = Float32Array.from(pixels, (value) => (value - this.mean) / this.std);
    let shape = [1, this.input.size, this.input.size];
    for (const layer of this.layers) {
      [x, shape] = ops[layer.type](x, shape, layer);
      if (layer.relu) {
        for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0;
      }
    }
    return x;
  }
}
