import { CharNet } from "./charnet.js";
import { photoPixels } from "./photo.js";

const SUPERSAMPLE = 4;
const PEN = 0.042;
const SAMPLE = [
  [[0.31, 0.79], [0.34, 0.68], [0.38, 0.55], [0.42, 0.42], [0.46, 0.3], [0.49, 0.22], [0.52, 0.2], [0.55, 0.26], [0.59, 0.38], [0.63, 0.52], [0.67, 0.66], [0.71, 0.8]],
  [[0.39, 0.57], [0.46, 0.565], [0.54, 0.56], [0.63, 0.56]],
];

const $ = (id) => document.getElementById(id);
const pad = $("pad");
const seen = $("seen");
const hint = $("hint");
const glyph = $("glyph");
const confidence = $("confidence");
const kind = $("kind");
const rows = [...document.querySelectorAll("#ranks li")];
const padContext = pad.getContext("2d");
const seenContext = seen.getContext("2d");
const work = document.createElement("canvas");
const workContext = work.getContext("2d", { willReadFrequently: true });

const state = {
  model: null,
  groups: null,
  strokes: SAMPLE.map((stroke) => stroke.slice()),
  sample: true,
  photo: null,
  active: null,
  frame: 0,
};

function pen(context, color, width) {
  context.strokeStyle = color;
  context.fillStyle = color;
  context.lineWidth = width;
  context.lineCap = "round";
  context.lineJoin = "round";
}

function trace(context, stroke, place) {
  const [x0, y0] = place(stroke[0]);
  context.beginPath();
  if (stroke.length === 1) {
    context.arc(x0, y0, context.lineWidth / 2, 0, Math.PI * 2);
    context.fill();
    return;
  }
  context.moveTo(x0, y0);
  for (let i = 1; i < stroke.length - 1; i++) {
    const [x1, y1] = place(stroke[i]);
    const [x2, y2] = place(stroke[i + 1]);
    context.quadraticCurveTo(x1, y1, (x1 + x2) / 2, (y1 + y2) / 2);
  }
  const [xn, yn] = place(stroke[stroke.length - 1]);
  context.lineTo(xn, yn);
  context.stroke();
}

function drawPad() {
  state.frame = 0;
  const size = pad.width;
  padContext.clearRect(0, 0, size, size);
  if (state.photo) {
    const { bitmap } = state.photo;
    const scale = Math.min(size / bitmap.width, size / bitmap.height);
    const width = bitmap.width * scale;
    const height = bitmap.height * scale;
    padContext.globalAlpha = 1;
    padContext.drawImage(bitmap, (size - width) / 2, (size - height) / 2, width, height);
    return;
  }
  padContext.globalAlpha = state.sample ? 0.4 : 1;
  pen(padContext, getComputedStyle(pad).color, size * PEN);
  for (const stroke of state.strokes) trace(padContext, stroke, ([x, y]) => [x * size, y * size]);
}

function requestDraw() {
  if (!state.frame) state.frame = requestAnimationFrame(drawPad);
}

function rasterize(strokes, { size, box, stroke }) {
  let left = Infinity;
  let top = Infinity;
  let right = -Infinity;
  let bottom = -Infinity;
  for (const line of strokes) {
    for (const [x, y] of line) {
      left = Math.min(left, x);
      right = Math.max(right, x);
      top = Math.min(top, y);
      bottom = Math.max(bottom, y);
    }
  }

  const full = size * SUPERSAMPLE;
  const span = Math.max(right - left, bottom - top, 0.04);
  const scale = ((box - stroke) * SUPERSAMPLE) / span;
  const centerX = (left + right) / 2;
  const centerY = (top + bottom) / 2;

  work.width = full;
  work.height = full;
  workContext.fillStyle = "#000";
  workContext.fillRect(0, 0, full, full);
  pen(workContext, "#fff", stroke * SUPERSAMPLE);
  for (const line of strokes) {
    trace(workContext, line, ([x, y]) => [(x - centerX) * scale + full / 2, (y - centerY) * scale + full / 2]);
  }

  const data = workContext.getImageData(0, 0, full, full).data;
  const pixels = new Float32Array(size * size);
  let peak = 0;
  for (let row = 0; row < size; row++) {
    for (let col = 0; col < size; col++) {
      let sum = 0;
      for (let dy = 0; dy < SUPERSAMPLE; dy++) {
        const offset = ((row * SUPERSAMPLE + dy) * full + col * SUPERSAMPLE) * 4;
        for (let dx = 0; dx < SUPERSAMPLE; dx++) sum += data[offset + dx * 4];
      }
      const value = sum / (255 * SUPERSAMPLE * SUPERSAMPLE);
      pixels[row * size + col] = value;
      peak = Math.max(peak, value);
    }
  }
  if (peak > 0) for (let i = 0; i < pixels.length; i++) pixels[i] /= peak;
  return pixels;
}

function showSeen(pixels) {
  const image = seenContext.createImageData(seen.width, seen.height);
  pixels.forEach((value, i) => {
    const level = Math.round(value * 255);
    image.data.set([level, level, level, 255], i * 4);
  });
  seenContext.putImageData(image, 0, 0);
}

function groups(classes) {
  const pick = (pattern) => classes.flatMap((label, i) => (pattern.test(label) ? [i] : []));
  return {
    all: pick(/^[0-9A-Za-z]$/),
    digits: pick(/^[0-9]$/),
    letters: pick(/^[A-Za-z]$/),
  };
}

function rank(logits, indices) {
  const top = Math.max(...indices.map((i) => logits[i]));
  const scores = indices.map((i) => Math.exp(logits[i] - top));
  const total = scores.reduce((sum, score) => sum + score, 0);
  return indices
    .map((i, k) => ({ label: state.model.classes[i], p: scores[k] / total }))
    .sort((a, b) => b.p - a.p);
}

function describe(label) {
  if (/[0-9]/.test(label)) return "a digit";
  const upper = label === label.toUpperCase();
  const other = upper ? label.toLowerCase() : label.toUpperCase();
  if (!state.model.classes.includes(other)) return "a letter, either case";
  return upper ? "a capital letter" : "a lowercase letter";
}

function percent(p) {
  if (p >= 0.995) return ">99%";
  if (p < 0.005) return "<1%";
  return `${Math.round(p * 100)}%`;
}

function showEmpty() {
  glyph.textContent = "?";
  glyph.classList.add("empty");
  confidence.textContent = "Your turn";
  kind.textContent = "Draw one character on the pad";
  rows.forEach((row) => (row.hidden = true));
  seenContext.clearRect(0, 0, seen.width, seen.height);
}

function showResult([best, ...rest]) {
  glyph.textContent = best.label;
  glyph.classList.remove("empty");
  confidence.textContent = percent(best.p);
  kind.textContent = `confident it is ${describe(best.label)}`;
  rows.forEach((row, i) => {
    const guess = rest[i];
    row.hidden = !guess;
    if (!guess) return;
    row.querySelector(".label").textContent = guess.label;
    row.querySelector(".value").textContent = percent(guess.p);
    row.querySelector("i").style.width = `${Math.max(guess.p * 100, 1)}%`;
  });
}

function mode() {
  return document.querySelector('input[name="mode"]:checked').value;
}

function predict() {
  if (!state.model) return;
  if (!state.photo && !state.strokes.length) {
    showEmpty();
    return;
  }
  const pixels = state.photo ? state.photo.pixels : rasterize(state.strokes, state.model.input);
  showSeen(pixels);
  const start = performance.now();
  const logits = state.model.logits(pixels);
  const elapsed = performance.now() - start;
  showResult(rank(logits, state.groups[mode()]));
  $("m-time").textContent = `${elapsed < 10 ? elapsed.toFixed(1) : Math.round(elapsed)} ms`;
}

function dropSample() {
  if (!state.sample && !state.photo) return;
  state.sample = false;
  state.photo = null;
  state.strokes = [];
  hint.hidden = true;
}

function clear() {
  dropSample();
  state.strokes = [];
  drawPad();
  predict();
}

function undo() {
  if (state.sample || state.photo) return clear();
  state.strokes.pop();
  drawPad();
  predict();
}

function locate(event) {
  const box = pad.getBoundingClientRect();
  const x = (event.clientX - box.left) / box.width;
  const y = (event.clientY - box.top) / box.height;
  return [Math.min(Math.max(x, 0), 1), Math.min(Math.max(y, 0), 1)];
}

pad.addEventListener("pointerdown", (event) => {
  if (event.pointerType === "mouse" && event.button !== 0) return;
  event.preventDefault();
  pad.setPointerCapture(event.pointerId);
  dropSample();
  state.active = { id: event.pointerId, stroke: [locate(event)] };
  state.strokes.push(state.active.stroke);
  requestDraw();
});

pad.addEventListener("pointermove", (event) => {
  if (!state.active || event.pointerId !== state.active.id) return;
  const events = event.getCoalescedEvents?.() ?? [];
  const { stroke } = state.active;
  for (const item of events.length ? events : [event]) {
    const [x, y] = locate(item);
    const [px, py] = stroke[stroke.length - 1];
    if (Math.hypot(x - px, y - py) > 0.002) stroke.push([x, y]);
  }
  requestDraw();
});

function finish(event) {
  if (!state.active || event.pointerId !== state.active.id) return;
  state.active = null;
  drawPad();
  predict();
}

pad.addEventListener("pointerup", finish);
pad.addEventListener("pointercancel", finish);
$("undo").addEventListener("click", undo);
$("clear").addEventListener("click", clear);

$("photo").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (!file || !state.model) return;
  let bitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    glyph.textContent = "!";
    confidence.textContent = "Can't open that file";
    kind.textContent = "Use a JPG or PNG photo";
    return;
  }
  const pixels = photoPixels(bitmap, state.model.input);
  if (!pixels) {
    glyph.textContent = "?";
    glyph.classList.add("empty");
    confidence.textContent = "No writing found";
    kind.textContent = "Use a photo of one dark character on plain paper";
    return;
  }
  state.sample = false;
  state.strokes = [];
  state.photo = { bitmap, pixels };
  hint.textContent = "Your photo. Draw on the pad to switch back to drawing.";
  hint.hidden = false;
  drawPad();
  predict();
});
for (const input of document.querySelectorAll('input[name="mode"]')) input.addEventListener("change", predict);

document.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
    event.preventDefault();
    undo();
  } else if (event.key === "Escape") {
    clear();
  }
});

const sizer = new ResizeObserver(() => {
  const size = Math.round(pad.clientWidth * (window.devicePixelRatio || 1));
  if (size && size !== pad.width) {
    pad.width = size;
    pad.height = size;
    drawPad();
  }
});
sizer.observe(pad);

const themeWatcher = new MutationObserver(drawPad);
themeWatcher.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawPad);

function showMetrics(model) {
  const { test_accuracy: accuracy, top3_accuracy: top3, parameters } = model.metrics;
  const share = (value) => `${(value * 100).toFixed(1)}%`;
  if (accuracy) {
    $("m-accuracy").textContent = share(accuracy);
    $("headline").textContent = `Reads ${share(accuracy)} of unseen handwritten characters correctly`;
  }
  if (top3) $("m-top3").textContent = share(top3);
  if (parameters) $("m-params").textContent = `${Math.round(parameters / 1000)}K`;
  $("m-size").textContent = `${(model.bytes / 1048576).toFixed(1)} MB`;
}

CharNet.load("model/charnet.json", (bytes) => {
  kind.textContent = `Loading model, ${(bytes / 1048576).toFixed(1)} MB received`;
})
  .then((model) => {
    state.model = model;
    state.groups = groups(model.classes);
    seen.width = model.input.size;
    seen.height = model.input.size;
    showMetrics(model);
    predict();
  })
  .catch((error) => {
    glyph.textContent = "!";
    confidence.textContent = "Model not loaded";
    kind.textContent =
      location.protocol === "file:"
        ? "Browsers block this from a local file. Run python -m http.server in the docs folder and open localhost:8000."
        : error.message;
  });
