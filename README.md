# Handwritten Character Recognition

A convolutional neural network that recognizes handwritten digits and letters, drawn on screen or uploaded as a photo. It is trained on EMNIST Balanced with PyTorch, reaches 90.02% accuracy on the held-out test set, and runs directly in the browser without any ML library.

**Live demo:** [omair446.github.io/handwritten-character-recognition](https://omair446.github.io/handwritten-character-recognition/)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omair446/handwritten-character-recognition/blob/main/notebooks/train_on_colab.ipynb)

![Web demo](assets/demo.png)

## Results

All numbers are measured on the 18,800 images of the EMNIST Balanced test set, which is never used for training or model selection.

| Metric | Value |
| --- | --- |
| Accuracy | 90.02% |
| Top-3 accuracy | 99.43% |
| Macro F1 | 0.899 |
| Parameters | 437,135 |
| Model size | 1.7 MB (float32) |
| Training time | about 28 minutes on a 2-core CPU, no GPU |

For reference, the original [EMNIST paper](https://arxiv.org/abs/1702.05373) reports 78.0% on this split, and published networks reach about 90 to 91% ([TextCaps](https://arxiv.org/abs/1904.08095) 90.46%, [WaveMix-Lite](https://arxiv.org/abs/2205.14375) 91.06%). Most of the remaining errors are characters that are ambiguous in handwriting even for people:

| Written | Read as | How often |
| --- | --- | --- |
| O | 0 | 44.8% of O |
| L | 1 | 36.5% of L |
| I | 1 | 33.8% of I |
| F | f | 31.8% of F |
| q | 9 | 27.3% of q |
| f | F | 27.0% of f |

![Training curves](assets/training_curves.png)

![Confusion matrix](assets/confusion_matrix.png)

![Random test samples](assets/test_samples.png)

## How it works

### Data

[EMNIST Balanced](https://www.nist.gov/itl/products-and-services/emnist-dataset) has 131,600 grayscale 28 × 28 images in 47 classes: the 10 digits, the 26 capitals and 11 lowercase letters. The other 15 lowercase letters (c, i, j, k, l, m, o, p, s, u, v, w, x, y, z) are merged with their capitals because they look the same when handwritten. Every class has 2,400 training and 400 test images. The raw files store each image transposed, so the loader flips them back, and 10% of the training set is held out for validation.

### Model

| Layer | Output |
| --- | --- |
| Conv 3×3, 32 filters, BatchNorm, ReLU | 32 × 28 × 28 |
| Max pool 2×2 | 32 × 14 × 14 |
| Conv 3×3, 64 filters, BatchNorm, ReLU | 64 × 14 × 14 |
| Conv 3×3, 64 filters, BatchNorm, ReLU | 64 × 14 × 14 |
| Max pool 2×2 | 64 × 7 × 7 |
| Conv 3×3, 128 filters, BatchNorm, ReLU | 128 × 7 × 7 |
| Max pool 2×2 | 128 × 3 × 3 |
| Dropout 0.3, Linear, ReLU | 256 |
| Dropout 0.3, Linear | 47 |

The layout is tuned for training on a CPU: only the first convolution runs at full resolution, and the channels-last memory format makes each training step about a third faster.

### Training

- AdamW with a one-cycle learning rate schedule (peak 3e-3), batch size 256, 20 epochs
- Augmentation applied to the whole batch at once with `affine_grid` and `grid_sample`: rotation up to 10°, shear up to 8°, scale from 0.9 to 1.12 and shifts up to 6%
- Label smoothing 0.05, dropout 0.3, weight decay 0.01
- The checkpoint with the best validation accuracy is kept

### Web demo

The demo in `docs/` is a static page, so GitHub Pages can host it for free.

1. The drawing is stored as vector strokes. Before each prediction the strokes are redrawn white on black so the character fills a 24-pixel box centered in a 28 × 28 grid, with a 2.9-pixel pen. This mirrors how the EMNIST images were produced, and the pen width matches the median stroke width measured on the training set.
2. `export_web.py` folds every batch norm into the convolution before it, writes the weights as raw float32 to `docs/model/charnet.bin` next to a JSON manifest, and checks the exported layers against PyTorch before saving.
3. **Upload photo** accepts a picture of one handwritten character. `docs/photo.js` cleans it the same way as `predict.py`: it detects a light or dark background, finds the ink, thickens thin pen strokes and centers the character.
4. `docs/charnet.js` runs the forward pass in plain JavaScript: convolution, max pooling and dense layers. Its outputs match PyTorch to within 1e-5, and one prediction takes about 30 ms on a modest CPU.

## Getting started

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Omair446/handwritten-character-recognition.git
cd handwritten-character-recognition
pip install -r requirements.txt
```

### Recognize your own images

The trained checkpoint is included, so this works right after installing:

```bash
python predict.py samples/*.png
```

```
samples/3.png         3  95.1%   5   1.3%   Z   1.0%
samples/5.png         5  91.9%   S   3.9%   8   0.2%
samples/7.png         7  98.8%   M   0.1%   Y   0.1%
samples/A.png         A  97.5%   a   1.2%   R   0.1%
samples/N.png         N  89.8%   n   3.2%   W   1.0%
samples/R.png         R  99.0%   r   0.1%   e   0.1%
samples/lower_b.png   b  97.8%   6   0.2%   B   0.1%
samples/lower_g.png   g  94.8%   9   2.1%   q   0.6%
```

The samples are real handwriting from the EMNIST test set. `predict.py` also handles photos and scans: it finds the ink, detects whether the background is light or dark, thickens thin pen strokes and centers the character the way EMNIST does.

### Train, evaluate and export

```bash
python train.py
python evaluate.py
python export_web.py
```

`train.py` downloads EMNIST (about 560 MB) into `data/` on the first run, trains on a GPU automatically when one is available, and keeps the best checkpoint in `checkpoints/`. Useful options are `--epochs`, `--batch-size`, `--lr`, `--no-augment` and `--split`, which trains on another EMNIST split (`digits`, `letters`, `mnist`, `byclass` or `bymerge`). `evaluate.py` writes the test metrics and the figures in `assets/`, and `export_web.py` updates the model files the web demo loads. The [Colab notebook](notebooks/train_on_colab.ipynb) runs the same steps on a free GPU.

### Run the demo locally

```bash
python -m http.server 8000 --directory docs
```

Then open http://localhost:8000. Opening `index.html` straight from disk does not work, because browsers block loading the model file over `file://`.

### Tests

```bash
pip install pytest
pytest
```

## Deploy the demo on GitHub Pages

1. Push the repository to GitHub.
2. Open **Settings**, then **Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**, pick the `main` branch and the `/docs` folder, and save.

About a minute later the site is live at `https://<your-username>.github.io/handwritten-character-recognition/`. Vercel and Netlify work as well: point them at the `docs` folder, there is no build step.

## Project structure

```
handwritten-character-recognition/
├── hcr/
│   ├── data.py          EMNIST loading, batch augmentation, normalization
│   ├── model.py         CharNet and checkpoint loading
│   ├── preprocess.py    turns any character image into EMNIST format
│   ├── export.py        batch norm folding, weight packing, NumPy reference
│   └── plots.py         training curves, confusion matrix, sample grid
├── train.py
├── evaluate.py
├── predict.py
├── export_web.py
├── checkpoints/         trained model and training history
├── docs/                web demo served by GitHub Pages
├── assets/              figures and metrics shown in this README
├── samples/             handwritten examples from the EMNIST test set
├── notebooks/           Colab notebook for GPU training
└── tests/
```

## Limitations

- The 15 merged lowercase letters cannot be told apart from their capitals, by design of the dataset.
- Pairs such as 0 and O, 1 and I, 2 and Z, 5 and S, or 9 and g are ambiguous in handwriting. The Digits and Letters filters in the demo resolve most of them.
- The model reads one character at a time. Whole words would need a segmentation step or a sequence model such as a CRNN trained with CTC loss.

## License

Released under the MIT License. EMNIST is published by NIST and described in Cohen et al., [EMNIST: an extension of MNIST to handwritten letters](https://arxiv.org/abs/1702.05373) (2017).
