# Lab 4: the grid-search stages A to H, explained

This file explains what each stage of the grid search changes, what the change does inside the network, and what we
learned from the results. The full numbers and plots are in [ANALYSIS.md](ANALYSIS.md). The stage definitions are in
[configs.py](configs.py) and the model is in [common.py](common.py).

---

## 0. How the staged search works

A full grid over every hyperparameter would need more than 100,000 configurations × 5 folds, which is impossible to
run. Instead, we start from one **baseline** and each stage changes **one group** of hyperparameters while everything
else stays at the baseline. This means every stage directly answers the question "what does this hyperparameter do?"

### The baseline (`Config` defaults, [common.py](common.py))

```
image 64×64×3  (full augmentation during training)
 → 3 conv blocks: [Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2], with 32 → 64 → 128 filters
 → flatten: 8×8×128 = 8,192 values
 → Dense(256) → BatchNorm → ReLU → Dropout 0.3
 → Dense(5)   (one output per flower class)

Training: Adam, lr 1e-3, no L1 / L2, batch 64, up to 60 epochs, early stopping after 8 epochs
          without improvement of the validation loss
```

Baseline result: **CV macro-F1 0.756 ± 0.016**, 2.19 M parameters, 8.4 MB on disk.

### Words used in the tables

| Term | Meaning |
|---|---|
| **CV F1** | Mean macro-F1 over the 5 cross-validation folds (± standard deviation across folds) |
| **Δ** | CV F1 minus the baseline (0.756) |
| **Params** | Number of trainable weights; it determines the size on disk (4 bytes each) |
| **Best epoch** | Mean epoch with the lowest validation loss; shows how fast the model learns |
| **s / epoch** | Training time per epoch on the GPU (RTX 4060 Laptop) |

### How big must a difference be to count?

Every experiment uses the **same 5 folds**, but the fold-to-fold noise is still about 0.01–0.03. **Differences
smaller than ≈ 0.015 are not reliable.** Several stages below have a "winner" that is really a tie with the baseline.

### What happens to the winners

Each stage's best variant (highest CV F1) is passed on to **Stage I**, which combines all the winners (see the end
of this file).

---

## Stage A: convolution layers and pooling

**Hyperparameters:** `n_conv` (number of conv layers) and `pool` (max pooling on or off).

| Varied | Values | Baseline |
|---|---|---|
| `n_conv` | 0, 1, 2, 3, 4, 5, 6 | 3 |
| `pool` | yes / no | yes |

### What a conv layer is

Each conv layer is a block of **Conv 3×3 → BatchNorm → ReLU → (MaxPool 2×2)**. The numbers 0 to 6 are the
**number of layers**, not the number of kernels. Each layer contains many kernels (filters), and that number is
fixed by the layer's position ([common.py:56](common.py#L56)):

| Layer | 1st | 2nd | 3rd | 4th | 5th | 6th |
|---|---|---|---|---|---|---|
| Kernels (output channels) | 32 | 64 | 128 | 256 | 256 | 256 |

- A **kernel** is a small 3×3 grid of weights that slides over the image and detects one pattern, such as an edge
  or a colour patch. Each kernel produces one feature map.
- A **layer** is a group of kernels that all run on the same input. Stacking layers lets the network combine edges
  into textures, and textures into petal shapes.
- **Pooling** keeps the largest value in every 2×2 square, which halves the width and height. It is applied only
  while the map is at least 8 px, so the smallest possible map is 4×4.

### The variants

- `A_conv0`: no convolutions. The 64×64×3 pixels are flattened straight into the dense layer, which makes it a plain
  MLP (multi-layer perceptron) on raw pixels.
- `A_conv{1,2,4,5,6}_pool`: 1 to 6 conv layers with pooling. The 3-layer version is the baseline.
- `A_conv{1,2,3}_nopool`: 1 to 3 conv layers **without** pooling. We stop at 3 because the model becomes huge.

### Why the parameter count jumps around

Almost all parameters sit in the first dense layer: (size of the flattened feature map) × 256 neurons.

| Variant | Final feature map | Inputs to the dense layer |
|---|---|---|
| 1 conv + pool | 32×32×32 | 32,768 |
| 3 conv + pool (baseline) | 8×8×128 | 8,192 |
| 4–6 conv + pool | 4×4×256 | 4,096 |
| 3 conv, **no pool** | 64×64×128 | **524,288**, so 134 M weights in that dense layer |

### Results

| Variant | CV F1 | Δ | Params | Disk | s / epoch |
|---|---|---|---|---|---|
| 0 conv (MLP on pixels) | 0.556 ± 0.028 | −0.200 | 3.15 M | 12 MB | 0.19 |
| 1 conv + pool | 0.685 ± 0.019 | −0.071 | 8.39 M | 32 MB | 0.33 |
| 2 conv + pool | 0.718 ± 0.016 | −0.037 | 4.22 M | 16 MB | 0.31 |
| 3 conv + pool (baseline) | 0.756 ± 0.016 | – | 2.19 M | 8.4 MB | 0.36 |
| 4 conv + pool | 0.762 ± 0.028 | +0.006 | 1.44 M | 5.5 MB | 0.33 |
| **5 conv + pool (winner)** | **0.776 ± 0.012** | **+0.021** | 2.03 M | 7.8 MB | 0.44 |
| 6 conv + pool | 0.767 ± 0.039 | +0.011 | 2.62 M | 10 MB | 0.49 |
| 1 conv, no pool | 0.667 ± 0.010 | −0.089 | 33.6 M | 128 MB | 0.71 |
| 2 conv, no pool | 0.698 ± 0.019 | −0.058 | 67.1 M | 256 MB | 1.47 |
| 3 conv, no pool | 0.731 ± 0.017 | −0.024 | 134.3 M | 512 MB | 3.08 |

### What we learned

1. **Convolutions matter more than any other factor we tested.** One conv layer adds 13 points over the MLP.
   Quality keeps rising up to 5 layers. The 6th layer adds nothing and makes training less stable (std 0.039).
2. **Pooling wins at every depth**, by 2–3 points, and the model is much smaller and faster. The 134 M-parameter
   unpooled network is 9× slower per epoch and still worse than the 2.2 M-parameter pooled one. Without pooling, the
   weights memorise pixel positions instead of learning features that work anywhere in the image.
3. **More parameters did not mean better results.** The best models in this stage are among the smallest.

The winner is **5 conv + pool**, and it is also the only clear win in stages B to H.

---

## Stage B: hidden dense layers and neurons

**Hyperparameter:** `hidden`, the classifier head that comes after the convolutions. It sets two things at once:

| Varied | Values | Baseline |
|---|---|---|
| Number of hidden dense layers | 1, 2, 3 | 1 |
| Width (neurons) of the first layer | 64, 128, 256, 512 | 256 |

Each extra layer is **half as wide** as the previous one, so "512, 3 layers" means 512 → 256 → 128. That gives
3 × 4 = 12 combinations, minus the baseline, for **11 runs**. Each hidden layer is
**Dense → BatchNorm → ReLU → Dropout 0.3**, followed at the end by the Dense(5) output.

Stage B uses the baseline's **3** conv layers, not Stage A's winner (5). Each stage is compared against the same
reference.

### Results

The first dense layer dominates the parameter count (8,192 × width), so depth barely changes the model size.

| Head | CV F1 | Params | Best epoch | s / epoch |
|---|---|---|---|---|
| 64 | 0.758 | 0.62 M | 24 | 0.29 |
| 128 | 0.747 | 1.14 M | 16 | 0.29 |
| **256 (baseline)** | 0.756 | 2.19 M | 15 | 0.36 |
| 512 | 0.747 | 4.29 M | 15 | 0.32 |
| **64-32 (winner)** | **0.764** | 0.62 M | 26 | 0.29 |
| 128-64 | 0.744 | 1.15 M | 16 | 0.30 |
| 256-128 | 0.753 | 2.22 M | 17 | 0.30 |
| 512-256 | 0.743 | 4.42 M | 15 | 0.41 |
| 64-32-16 | 0.757 | 0.62 M | 34 | 0.43 |
| 128-64-32 | 0.758 | 1.15 M | 29 | 0.35 |
| 256-128-64 | 0.749 | 2.23 M | 19 | 0.40 |
| 512-256-128 | 0.751 | 4.45 M | 21 | 0.46 |

### What we learned

1. **The head barely matters.** All 11 variants are within ±0.013 of the baseline, which is within the noise. The
   quality comes from the convolutions, and the head only has to combine features that are already good.
2. **Narrow heads are as good or slightly better.** 64 or 64-32 neurons match 512-256 with **7× fewer parameters**
   (0.62 M vs 4.4 M, 2.4 MB vs 17 MB). Wide heads overfit a little more: 512-256-128 has the largest train/val gap
   (0.13).
3. **More layers slow convergence without improving the result.** 64-32-16 needs 34 epochs to reach its best,
   against 15 for the baseline.

The "winner" **64-32** won by only 0.008, which is noise. The real conclusion is that **a small head is enough**.

---

## Stage C: activation function

**Hyperparameter:** `activation`, the non-linearity used after every conv and dense layer.

| Varied | Values | Baseline |
|---|---|---|
| `activation` | ReLU, LeakyReLU (slope 0.1), ELU, GELU, tanh, sigmoid | ReLU |

### What the activations do

| Activation | Formula (roughly) | Behaviour |
|---|---|---|
| **ReLU** | max(0, x) | Simple and fast. The gradient is 1 for positive inputs, but neurons can "die" (output 0 forever) |
| **LeakyReLU** | x if x > 0, else 0.1·x | Like ReLU, but negative inputs keep a small gradient, so neurons cannot die |
| **ELU** | x if x > 0, else eˣ − 1 | Smooth, and its outputs are closer to zero-centred |
| **GELU** | x · Φ(x) | Smooth version of ReLU, used in transformers and ConvNeXt |
| **tanh** | (eˣ − e⁻ˣ)/(eˣ + e⁻ˣ) | Saturating: outputs stay in (−1, 1) and the gradient → 0 for large inputs |
| **sigmoid** | 1/(1 + e⁻ˣ) | Saturating: outputs stay in (0, 1), are never zero-centred, and the gradient is ≤ 0.25 |

### Results

| Activation | CV F1 | Δ | Best epoch |
|---|---|---|---|
| **LeakyReLU (winner)** | **0.759 ± 0.020** | +0.003 | 19.6 |
| ReLU (baseline) | 0.756 ± 0.016 | – | 15.0 |
| GELU | 0.754 ± 0.012 | −0.001 | 16.4 |
| ELU | 0.749 ± 0.009 | −0.007 | 26.0 |
| tanh | 0.729 ± 0.015 | −0.026 | 35.4 |
| sigmoid | 0.638 ± 0.011 | **−0.118** | 17.6 |

The parameter count does not change (activations have no weights), and neither does the time per epoch
(0.30–0.37 s).

### What we learned

1. **The ReLU family is tied.** ReLU, LeakyReLU, GELU and ELU are all within noise. LeakyReLU "won" by 0.003.
2. **Saturating activations are clearly worse.** tanh learns much more slowly (best epoch 35 vs 15). Sigmoid
   underfits: train and validation F1 both stay around 0.65 and jump by ±0.1 from epoch to epoch. Its small,
   off-centre gradient makes learning through 4 stacked layers slow and unstable, even with BatchNorm.

---

## Stage D: learning rate

**Hyperparameter:** `lr`, the step size of the Adam optimizer.

| Varied | Values | Baseline |
|---|---|---|
| `lr` | 1e-2, 3e-3, 1e-3, 3e-4, 1e-4 | 1e-3 (Adam's default) |

The learning rate controls how far the weights move at each update. If it is too large, training jumps around the
minimum or settles in a bad region. If it is too small, training is slow, and early stopping can end the run before
the model has learned enough.

### Results

| Learning rate | CV F1 | Δ | Best epoch |
|---|---|---|---|
| 1e-2 | 0.726 ± 0.010 | −0.029 | 16.4 |
| 3e-3 | 0.742 ± 0.021 | −0.013 | 16.6 |
| **1e-3 (baseline, winner)** | **0.756 ± 0.016** | – | 15.0 |
| 3e-4 | 0.740 ± 0.023 | −0.016 | 17.6 |
| 1e-4 | 0.735 ± 0.020 | −0.021 | 23.2 |

### What we learned

1. **The results form an inverted U, and the optimum is the default, 1e-3.** It is the only stage where the
   baseline itself is the winner.
2. At **1e-2** the validation curve is noisier and the model ends at a worse optimum. It never beat the baseline in
   any fold.
3. At **1e-4** learning is slower (best epoch 23 instead of 15), and early stopping ends the run before the model has
   caught up.
4. The learning rate does not change the time per epoch (0.30 s for all). The total time depends only on how many
   epochs early stopping allows.

---

## Stage E: L1 and L2 regularisation

**Hyperparameters:** `l1` and `l2`, penalties on the size of the weights.

| Varied | Values | Baseline |
|---|---|---|
| `l1` | 0, 1e-6, 1e-5 (and 1e-4 once) | 0 |
| `l2` | 0, 1e-4, 1e-3 | 0 |

This is a full 3 × 3 grid plus one strong-L1 run, for **9 runs** besides the baseline.

### What L1 and L2 do

Both add a penalty to the loss so the network prefers small weights, which reduces overfitting. They are applied
only to weights, not to biases or BatchNorm parameters ([common.py:528](common.py#L528), [common.py:553](common.py#L553)).

- **L2 (weight decay):** penalty λ₂ · Σ w². It shrinks all weights smoothly towards zero but rarely to exactly zero.
- **L1:** penalty λ₁ · Σ |w|. It pushes many weights to **exactly zero**, which makes the model sparse.

### Results (CV F1)

| L1 \ L2 | 0 | 1e-4 | 1e-3 |
|---|---|---|---|
| **0** | 0.756 (baseline) | 0.750 | 0.741 |
| **1e-6** | 0.744 | **0.760 (winner)** | 0.745 |
| **1e-5** | 0.747 | 0.757 | 0.747 |
| **1e-4** | 0.729 | – | – |

### What we learned

1. **Small L1 and L2 values make no difference.** Every result between 0.741 and 0.760 is within noise. The winner
   (L1 1e-6 + L2 1e-4) is only +0.004.
2. **Strong L1 (1e-4) hurts** (−0.026). It sets too many weights to zero and the model underfits: it has the lowest
   train F1 of the stage (0.79).
3. **No effect on cost.** The time per epoch stays at 0.31 s, and the size on disk does not change, because zeroed
   weights are still stored as 32-bit floats.
4. **Why the effect is so small:** the network is already regularised by augmentation, BatchNorm, dropout and early
   stopping. Weight penalties are the weakest of these tools.

---

## Stage F: dropout and batch normalisation

**Hyperparameters:** `dropout` and `batchnorm`.

| Varied | Values | Baseline |
|---|---|---|
| `dropout` | 0, 0.1, 0.2, 0.3, 0.4, 0.5 | 0.3 |
| `batchnorm` | on / off | on |

This is a full 6 × 2 grid minus the baseline, for **11 runs**.

### What they do

- **Dropout** (after each hidden dense layer): during training, each neuron is switched off with probability p.
  The network cannot rely on any single neuron, which reduces overfitting. At test time all neurons are used.
- **Batch normalisation** (after each conv and dense layer): normalises each channel to mean 0 and std 1 over the
  current batch, then rescales it with 2 learned parameters. Training becomes faster and more stable. Because the
  batch statistics are noisy, it also acts as a mild regulariser.

### Results (CV F1)

| Dropout | 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | mean |
|---|---|---|---|---|---|---|---|
| **with BN** | 0.740 | 0.757 | 0.743 | 0.756 (baseline) | 0.741 | **0.758 (winner)** | **0.749** |
| **without BN** | 0.716 | 0.730 | 0.737 | 0.739 | 0.744 | 0.743 | 0.735 |

### What we learned

1. **BatchNorm helps**, by 1.4 points on average, and it wins at 5 of the 6 dropout values. It costs about 15 % more
   time per epoch (0.30 vs 0.26 s).
2. **Without BN, dropout clearly helps.** F1 rises steadily from 0.716 (no dropout, largest train/val gap 0.13) to
   about 0.744 at 0.4–0.5.
3. **With BN, dropout shows no clear trend** (0.740–0.758, zig-zag). BN already regularises, so dropout on top of it
   adds little. Using no dropout at all is still the worst option in both rows.

The winner, **dropout 0.5 + BN**, is only +0.002 over the baseline, which is noise.

---

## Stage G: data augmentation

**Hyperparameter:** `aug`, the random changes applied to each training image every time it is used
([common.py:274](common.py#L274)). Validation and test images are never augmented.

| Level | What it does |
|---|---|
| `none` | The image is used as is |
| `flip` | Random horizontal flip (50 %) |
| `full` (baseline) | Flip + random zoom (crop 75–100 % of the side) with shift + rotation ±15° + brightness, contrast and saturation jitter ±20 % |

Augmentation creates new, slightly different versions of the 2,500 training images in every epoch. The network
sees "new" flowers and cannot simply memorise the training set.

### Results

| Augmentation | CV F1 | Δ | Best epoch | Train/val F1 gap |
|---|---|---|---|---|
| none | 0.675 ± 0.016 | **−0.080** | 4.4 | 0.20 (0.30 at the last epoch) |
| flip only | 0.709 ± 0.022 | −0.047 | 6.4 | 0.15 |
| **full (baseline, winner)** | **0.756 ± 0.016** | – | 15.0 | 0.10 |

### What we learned

1. **Augmentation is the most effective regulariser in the whole grid.** Without it, the network memorises the
   training images within about 10 epochs (train F1 → 1.0) while the validation loss starts rising after epoch
   3–4. This is textbook overfitting (see [the curves](results/runs/G_aug-none/curves.png)).
2. **Flip alone is not enough.** The zoom, shift, rotation and colour jitter of `full` add another 4.7 points.
3. Runs without augmentation are cheaper overall (16 s vs 41 s for 5 folds), but only because early stopping ends
   them so soon.

---

## Stage H: recurrence (GRU / LSTM)

**Hyperparameters:** `rnn` (none / GRU / LSTM), together with `n_conv`.

| Variant | What it is |
|---|---|
| `H_cnn_gru` | 3 conv layers, then a **GRU** reads the 8×8×128 feature map row by row |
| `H_cnn_lstm` | Same, with an **LSTM** |
| `H_pixel_gru` | **No convolutions**: a GRU reads the 64 pixel rows of the image directly |

### How an RNN reads an image ([common.py:385](common.py#L385))

The feature map (C × H × W) is turned into a **sequence of H rows**, where each row is a vector of C × W numbers.
The RNN reads the rows from top to bottom and keeps a memory of 128 numbers. Its last state replaces the
"flatten" step and goes into the dense head.

- **GRU** (Gated Recurrent Unit): 2 gates (update, reset). Simpler, with fewer parameters.
- **LSTM** (Long Short-Term Memory): 3 gates plus a separate cell state. More parameters.

### Results

| Model | CV F1 | Δ | Params | Disk |
|---|---|---|---|---|
| 3 conv + GRU | 0.749 ± 0.014 | −0.006 | **0.57 M** | 2.2 MB |
| 3 conv + LSTM | 0.727 ± 0.030 | −0.029 | 0.72 M | 2.8 MB |
| GRU on pixel rows (no conv) | 0.642 ± 0.012 | −0.113 | 0.16 M | 0.6 MB |
| *reference: 3 conv, no RNN (baseline, winner)* | *0.756 ± 0.016* | – | *2.19 M* | *8.4 MB* |
| *reference: MLP on pixels (Stage A)* | *0.556 ± 0.028* | – | *3.15 M* | *12 MB* |

### What we learned

1. **Recurrence does not improve an image classifier.** The CNN + GRU ties with the baseline and the LSTM is worse.
   A flower has no natural top-to-bottom order for a sequence model to exploit.
2. **The CNN + GRU is 4× smaller for the same quality.** The GRU summarises the feature map into 128 numbers instead
   of flattening it into 8,192 dense-layer inputs.
3. **The pixel-row GRU beats the MLP on pixels** (0.642 vs 0.556) with 20× fewer parameters, because it reuses the
   same weights for every row. It is still far behind any CNN.
4. The LSTM is less stable across folds (std 0.030) and has more parameters than the GRU for a worse result.

Since no RNN beat the baseline, Stage I uses **no RNN**.

---

## Summary: stages A to H at a glance

| Stage | Hyperparameter(s) | Values tried | Winner | Effect |
|---|---|---|---|---|
| A | conv layers, pooling | 0–6 layers, pool on/off | **5 conv + pool** | **Large: +22 points vs. MLP; pooling +2–3** |
| B | hidden dense layers / neurons | 1–3 layers × 64–512 neurons | 64-32 | Noise; small heads are enough |
| C | activation | ReLU, LeakyReLU, ELU, GELU, tanh, sigmoid | LeakyReLU | Noise within the ReLU family; sigmoid −12 |
| D | learning rate | 1e-2 … 1e-4 | 1e-3 (baseline) | Inverted U, −1.3 to −3 points away from 1e-3 |
| E | L1, L2 | 0 / 1e-6 / 1e-5 / 1e-4 × 0 / 1e-4 / 1e-3 | L1 1e-6 + L2 1e-4 | Noise; strong L1 −2.6 |
| F | dropout, BatchNorm | 0–0.5 × BN on/off | dropout 0.5 + BN | BN +1.4; dropout only matters without BN |
| G | augmentation | none, flip, full | full (baseline) | **Large: +8 points** |
| H | recurrence | none, CNN+GRU, CNN+LSTM, pixel GRU | none (baseline) | No gain; GRU makes the model 4× smaller |

**Overall:** the architecture (convolutions + pooling) and augmentation explain almost all of the improvement. The
head size, activation (within the ReLU family), L1 / L2 and dropout (with BN) make differences within the noise.

### What happens next: Stage I

Stage I builds one model from all the winners: **5 conv + pooling, head 64-32, LeakyReLU, lr 1e-3, L1 1e-6 /
L2 1e-4, dropout 0.5 + BN, full augmentation, no RNN**.

| Experiment | Image size | Max epochs / patience | CV F1 |
|---|---|---|---|
| `I_combined_64` | 64 px | 60 / 8 | 0.775 ± 0.026 |
| `I_combined_128` | 128 px | 60 / 8 | 0.790 ± 0.034 |
| **`I_combined_128_long`** | **128 px** | **100 / 15** | **0.839 ± 0.016** |

At 64 px the combination (0.775) is no better than Stage A's winner alone (0.776). Most stage wins were noise, and
several of them are overlapping forms of regularisation. The real extra gains came from **higher resolution** (128 px)
and **training longer** (more patience before early stopping). See [ANALYSIS.md §4](ANALYSIS.md) for details.
