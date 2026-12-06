# Lab 4 bonus boost: the models, the choices and how they fit together

This file explains every model of the bonus boost: how it works, why it is built the way it is, what each training
choice does, and how the models are combined into the two submissions. It follows the structure of
[STAGES_EXPLAINED.md](../STAGES_EXPLAINED.md). The full tables are in [README.md](README.md), the summary is in
[ANALYSIS.md §13](../ANALYSIS.md), and the code is [run_boost.py](run_boost.py).

---

## 0. How the boost works

### The goal

The bonus goes to the teams with the best **macro-F1**. After the grid search (lab4) our numbers were:

| | CV macro-F1 | Test macro-F1 |
|---|---|---|
| Best own model, `I_combined_128_long` (5 fold models) | 0.839 | 0.874 |
| Pretrained ConvNeXt-Tiny (5 fold models) | 0.961 | 0.972 |

We don't know yet whether the instructor accepts pretrained models, so the boost has **two separate tracks**:

| Track | Rule | Starting point |
|---|---|---|
| **Scratch** | every weight starts random, every architecture is our own | `I_combined_128_long` |
| **Pretrained** | ImageNet-pretrained backbones from torchvision, fine-tuned on the flowers | ConvNeXt-Tiny |

### What stays the same as lab4

Everything that makes the results comparable is reused unchanged from [common.py](../common.py):

- the **same 5 CV folds and the same 551-image test set** (`processed_data/splits.json`, seed 42)
- the same **cached images** (now also at 160 and 192 px) and ImageNet normalisation
- the same **GPU augmentation** `full`: flip + zoom 75–100 % with shift + rotation ±15° + brightness / contrast /
  saturation ±20 %
- the same seeds per fold (42 + fold number), the same plots (`curves.png`, `confusion_matrix.png`)
- the same output per experiment: `summary.json`, `history.json`, `oof_pred.npy`, `oof_prob.npy`,
  `model_summary.txt`, plus one row in `results/experiments.csv`

### The rule for the test set

**No choice in the boost looks at the test set.** Models, settings and ensemble members are all chosen on the
3,119 CV images (their out-of-fold predictions). The test set is only used at the end to report the result.

### How the pieces fit together

```
                 SCRATCH TRACK                                     PRETRAINED TRACK
  lab4 model ─┐                                     ConvNeXt-Tiny (lab4) ─┐
  FlowerNet + new recipe (128 px) ─┤                ConvNeXt-Small ───────┤
  ResFlowerNet (160 px) ───────────┤                EfficientNetV2-S ─────┤
  ResFlowerNet-L (192 px) ─────────┘                ConvNeXt-Base ────────┘
          │  each: 5-fold CV → 5 fold models              │  each: 5-fold CV → 5 fold models
          ▼                                               ▼
  every combination of the 4 families           every combination of the 4 families
  scored on the OOF predictions (CV)            scored on the OOF predictions (CV)
          │  best one = submission                        │  best one = submission
          ▼                                               ▼
  test set, once: macro-F1 0.916                test set, once: macro-F1 0.987
```

A **model family** is one architecture + one training setup. Cross-validation trains it 5 times (once per fold), so
every family gives **5 fold models**. On the test set we always use the average of the 5 (an ensemble, see §5).

### Words used in the tables

| Term | Meaning |
|---|---|
| **CV F1** | Mean macro-F1 of the 5 fold models, each on its own validation fold (± standard deviation over folds) |
| **OOF F1** | Out-of-fold: every CV image gets the prediction of the one fold model that did not train on it; macro-F1 over all 3,119 images at once. Used to score ensembles |
| **Test F1** | Macro-F1 on the 551 hold-out images of the average of the 5 fold models |
| **Params** | Number of weights; size on disk = 4 bytes each |
| **Mult-adds** | Multiply-add operations for one image, a measure of compute (G = billion) |
| **TTA** | Test-time augmentation (§4) |

### How big must a difference be to count?

- **CV:** fold-to-fold noise is about 0.01–0.015, so differences below ≈ 0.01 are not reliable. Because every model
  uses the same folds, we also compare fold by fold ("ahead on all 5 folds" is a strong signal).
- **Test:** with 551 images one error is 0.18 points. The standard error of the test score is about **1.2 points**
  at F1 ≈ 0.92 and **0.5 points** at F1 ≈ 0.98. Test differences smaller than that are noise.

---

## 1. The new training recipe (scratch track)

The lab4 analysis (§4 of ANALYSIS.md) found that the best model was limited by its **training budget**, not by its
architecture: giving it more patience added +4.9 points. So the first step was a better training recipe. Every part
of it is a standard technique for training image classifiers from scratch.

| Part | lab4 | Boost (scratch) |
|---|---|---|
| Optimizer | Adam, L2 added to the gradient | **AdamW**, decoupled weight decay 0.05 |
| Learning rate | constant 1e-3 | **2e-3, 3 warm-up epochs, then cosine decay to 0** over 100 epochs |
| Loss | cross-entropy | cross-entropy with **label smoothing 0.1** |
| Mixing images | – | **MixUp or CutMix on 50 % of the batches** |
| Precision | 32-bit | **mixed precision** (16-bit where safe) |
| Epochs / early stopping | max 100, patience 15 | max 100, **patience 25** (on the validation loss, best weights restored) |
| Augmentation, batch size | `full`, 64 | unchanged: `full`, 64 |

### What each part does

**AdamW (decoupled weight decay).** Weight decay pulls every weight a little towards zero after each step, which
keeps the model simple. In plain Adam an L2 penalty is mixed into the gradient and then rescaled by Adam's per-weight
step sizes, so weights with large gradients are barely regularised. AdamW applies the decay **separately**, the same
for every weight. It is the standard optimizer for modern CNNs. As in lab4, biases and BatchNorm parameters get no
decay ([common.py:485](../common.py#L485)).

**Warm-up + cosine learning-rate schedule.**

```
lr
2e-3 |      ____
     |    /      ‾‾‾‾‾‾----___
     |  /                     ‾‾--__
     |/                             ‾‾-_
  0  +--------------------------------------  epoch
     0  3                                 100
       warm-up          cosine decay
```

- **Warm-up (3 epochs):** the learning rate grows linearly from almost 0 to 2e-3. At the start, the weights are
  random and BatchNorm statistics are unstable, so big steps could throw the model into a bad region.
- **Cosine decay:** a high learning rate in the middle explores widely; the slow decay at the end lets the model
  settle precisely into a minimum. With a constant rate (lab4), the model keeps jumping around the minimum, which is
  why its validation loss stayed noisy and early stopping triggered too soon.
- The schedule is updated after every batch (38 batches per epoch), not per epoch.

**Label smoothing 0.1.** Instead of the target "100 % this class", the model learns "92 % this class, 2 % each other
class" (0.9 + 0.1 / 5 = 0.92). It stops the network from pushing its outputs to extreme confidence, which is a form of
overfitting, and it helps with the label noise found in lab4 (§9 of ANALYSIS.md: some "daisies" are gerberas).

**MixUp and CutMix.** In half of the batches, every image is mixed with another random image of the same batch:

| | How it mixes two images A and B | Label |
|---|---|---|
| **MixUp** (25 % of batches) | blends the pixels: λ·A + (1 − λ)·B, with λ ~ Beta(0.2, 0.2), so usually close to 0 or 1 | λ of A's class + (1 − λ) of B's class |
| **CutMix** (25 % of batches) | pastes a random rectangle of B into A; the rectangle covers 1 − λ of the image, λ ~ uniform | weighted by the area each image covers |

Both make the training task harder and more varied than the 2,500 training images alone. The network can't rely on
one small detail (CutMix may cover it) and learns smoother decision boundaries between classes (MixUp). They are the
reason the scratch models can train for 100 epochs without memorising the training set.

**Mixed precision.** Most operations run in 16-bit floats, which the RTX 4060's tensor cores compute much faster;
a gradient scaler prevents tiny gradients from rounding to zero. It changes speed, not quality: the lab4 architecture
trains at 0.87 s per epoch instead of 1.33 s.

**Early stopping with patience 25.** With a cosine schedule the best epochs come near the end, when the learning
rate is small. A patience of 25 epochs lets the run reach that phase. The validation loss used for early stopping is
plain cross-entropy (no smoothing, no mixing), so it is comparable between models.

### The test: same architecture, new recipe (`S_flowernet_recipe_128`)

To measure the recipe alone, the first experiment trains **exactly the lab4 winner** (5 conv + pool, head 64-32,
LeakyReLU, dropout 0.5 + BN, 128 px, 1.24 M parameters) with the new recipe.

| Fold | lab4 recipe | New recipe | Δ |
|---|---|---|---|
| 0 | 0.829 | 0.855 | +0.026 |
| 1 | 0.865 | 0.887 | +0.022 |
| 2 | 0.819 | 0.860 | +0.041 |
| 3 | 0.842 | 0.863 | +0.021 |
| 4 | 0.843 | 0.867 | +0.024 |
| **CV F1** | **0.839 ± 0.016** | **0.866 ± 0.011** | **+0.027** |

### What we learned

1. **The recipe alone adds +2.7 points, on every fold.** The lab4 architecture was much better than lab4's training
   could show.
2. **The model was still improving at the end.** The best epoch was 89–99 of 100 on every fold, and no fold stopped
   early. A longer schedule would probably add a little more.
3. **Same size, and even faster.** 1.24 M parameters and 0.28 G mult-adds, as before. It trains for more epochs (100
   instead of ~74), but mixed precision makes each epoch faster, so a fold takes 2.0 min instead of 2.3.

---

## 2. ResFlowerNet: our own residual CNN (scratch track)

With the recipe fixed, the next question was whether a better **architecture** helps. The lab4 grid showed two
limits of the plain CNN: a 6th conv layer made it worse and less stable (Stage A), and most parameters sat in the
flatten → dense layer. ResFlowerNet removes both limits.

### How it is built ([run_boost.py](run_boost.py), `ResFlowerNet`)

```
image  3 × S × S
 → stem:    Conv 3×3, stride 2 (32) → BN → LeakyReLU → Conv 3×3 (32) → BN → LeakyReLU        S/2 × S/2
 → stage 1: residual blocks, 64 channels                                                    S/2
 → stage 2: residual blocks, 128 channels  (first block: stride 2)                          S/4
 → stage 3: residual blocks, 256 channels  (first block: stride 2)                          S/8
 → stage 4: residual blocks, 384 or 512 channels (first block: stride 2)                    S/16
 → global average pooling → Dropout 0.3 → Linear(5)
```

### The residual block

```
      ┌──────────────── shortcut ───────────────────┐
x ────┤                                            (+) ──► LeakyReLU ──► out
      └─► Conv 3×3 ► BN ► LeakyReLU ► Conv 3×3 ► BN ┘
```

- The two convolutions only learn a **correction** F(x) that is added to the input: out = act(F(x) + x). If a block
  has nothing useful to add, F(x) ≈ 0 and the block passes x through. Extra depth can therefore no longer make the
  network worse, which is what happened to the plain 6-layer CNN in lab4.
- In backpropagation the "+ x" gives the gradient a direct path to the early layers, so a deeper network still trains
  from scratch.
- **When the shape changes** (first block of a stage: half the resolution, more channels), x is adapted by the
  shortcut: 2×2 average pooling + 1×1 convolution + BN.
- **Zero-initialised last BN:** the scale of every block's last BatchNorm starts at 0, so F(x) = 0 at the start and
  every block begins as a pass-through. The network "switches on" its blocks gradually, which makes the first epochs
  stable.

### The other choices

| Choice | Why |
|---|---|
| **Stride-2 convolutions instead of MaxPool** | The network learns how to downsample instead of always keeping the maximum |
| **Stem with stride 2** | Halves the resolution right away: the large early feature maps are the most expensive part of a CNN |
| **Global average pooling instead of flatten** | Each of the last 384 / 512 feature maps is averaged into one number. In lab4's model the flatten → Dense(64) layer alone had 262 k weights (21 %); here the whole head has 2 k. Less to overfit, and the network works at any input size |
| **No hidden dense layers** | Stage B showed that the head barely matters once the conv features are good |
| **LeakyReLU (slope 0.1)** | The lab4 Stage C winner (tied with ReLU) |
| **BatchNorm everywhere, one dropout (0.3) before the output** | Stage F: with BN, dropout adds little; one light dropout on the pooled features is enough |
| **Channels double per stage** | Standard design: when the resolution halves, the network can afford more feature maps at the same cost |
| **Higher resolution (160 / 192 px)** | Stage I showed +1.5 to +6 points from 64 → 128 px; petal shape and texture separate roses from tulips |

### The two sizes

**ResFlowerNet, 160 px** (`S_resflownet_160`): channels 64-128-256-384, blocks 1-2-2-2.

| Part | Output shape | Params |
|---|---|---|
| Input | 3 × 160 × 160 | – |
| Stem (2 conv) | 32 × 80 × 80 | 10,208 |
| Stage 1: 1 block, 64 ch | 64 × 80 × 80 | 57,728 |
| Stage 2: 2 blocks, 128 ch | 128 × 40 × 40 | 525,568 |
| Stage 3: 2 blocks, 256 ch | 256 × 20 × 20 | 2,099,712 |
| Stage 4: 2 blocks, 384 ch | 384 × 10 × 10 | 4,968,192 |
| Global average pooling → Dropout → Linear | 384 → 5 | 1,925 |
| **Total** | | **7,663,333** (29 MB, 2.6 G mult-adds) |

**ResFlowerNet-L, 192 px** (`S_resflownet_large_192`): channels 64-128-256-**512**, blocks **2-2-3-2**.

| Part | Output shape | Params |
|---|---|---|
| Input | 3 × 192 × 192 | – |
| Stem (2 conv) | 32 × 96 × 96 | 10,208 |
| Stage 1: 2 blocks, 64 ch | 64 × 96 × 96 | 131,712 |
| Stage 2: 2 blocks, 128 ch | 128 × 48 × 48 | 525,568 |
| Stage 3: 3 blocks, 256 ch | 256 × 24 × 24 | 3,280,384 |
| Stage 4: 2 blocks, 512 ch | 512 × 12 × 12 | 8,393,728 |
| Global average pooling → Dropout → Linear | 512 → 5 | 2,565 |
| **Total** | | **12,344,165** (47 MB, 5.6 G mult-adds) |

Each has 2 + 2 × (number of blocks) conv layers on the main path: 16 for the 160 px model, 20 for the large one (plus
the 1×1 shortcut convolutions). The full layer-by-layer listing is in `results/runs/<exp_id>/model_summary.txt`.

### Results

| Fold | lab4 | FlowerNet + recipe | ResFlowerNet 160 | ResFlowerNet-L 192 |
|---|---|---|---|---|
| 0 | 0.829 | 0.855 | 0.882 | **0.882** |
| 1 | 0.865 | 0.887 | 0.886 | **0.901** |
| 2 | 0.819 | 0.860 | 0.854 | **0.868** |
| 3 | 0.842 | 0.863 | 0.864 | 0.863 |
| 4 | 0.843 | 0.867 | 0.864 | **0.869** |
| **CV F1** | 0.839 ± 0.016 | 0.866 ± 0.011 | 0.870 ± 0.012 | **0.877 ± 0.014** |
| Params | 1.24 M | 1.24 M | 7.66 M | 12.34 M |
| s / epoch | 1.33 | 0.87 | 3.4 | 6.8 |
| Time per fold | 2.3 min | 2.0 min | 7.8 min | 16 min |
| Best epoch (mean) | 59 | 95 | 84 | 79 |
| Test F1 (5 fold models) | 0.874 | 0.897 | 0.930 | 0.919 |

### What we learned

1. **The architecture adds less than the recipe.** ResFlowerNet at 160 px is +0.4 points over the lab4 network with
   the same recipe (within noise); the large version is +1.0 and is ahead of or tied with the others on every fold.
   Compare: the recipe alone was +2.7.
2. **The cost grows much faster than the quality.** 10× the parameters, 20× the compute per image and 8× the training
   time for +1 point. This matches the lab4 conclusion "bigger is not better" for a dataset of 3,119 images.
3. **The learning curves are healthy** ([curves](results/runs/S_resflownet_large_192/curves.png)): noisy during the
   high-learning-rate phase (epochs 1–15), then train and validation loss fall together and flatten around epoch 75
   as the learning rate approaches 0. The validation loss never rises again, so there is no classic overfitting,
   even though train F1 reaches 0.99 against 0.88 on validation.
4. **Fold 2 is the hardest fold for every model** (−1 to −3 points). Not because of the class balance (all folds are
   stratified) but because of the photos: fold 2 contains 21 of the 70 images that all 58 lab4 models got wrong
   (the other folds: 10–13 each).
5. **On the test set the ranking flips** (160 px: 0.930, large: 0.919). The difference is 6 images out of 551, well
   within the test noise of ±1.2 points. That is why the CV ranking decides.

---

## 3. Pretrained backbones (pretrained track)

### How transfer learning works here

1. **Start from ImageNet weights.** Each backbone was trained by the torchvision team on ImageNet-1k (1.28 M photos,
   1,000 classes). Its layers already detect edges, textures, petals and shapes.
2. **Replace only the last layer.** The 1,000-class output layer becomes a new, randomly initialised 5-class layer
   ([common.py:437](../common.py#L437)). Everything else keeps its pretrained weights.
3. **Fine-tune everything** with a small learning rate, so the pretrained features are adjusted to flowers without
   being destroyed. All layers train; nothing is frozen.

Shared settings: 224 px input (the resolution these weights were trained at; EfficientNetV2-S was trained at 384),
ImageNet normalisation, AdamW, 1 warm-up epoch + cosine decay over max 12 epochs, patience 4, label smoothing 0.1,
mixed precision, augmentation `full`. **No MixUp / CutMix:** the backbones learn the task in a few epochs, and mixing
would mainly slow that down.

| Backbone | lr | Batch | Weight decay | Why |
|---|---|---|---|---|
| ConvNeXt-Small | 1e-4 | 32 | 0.05 | Same as ConvNeXt-Tiny in lab4, which worked well |
| EfficientNetV2-S | 3e-4 | 32 | 0.01 | EfficientNets use BatchNorm and are usually fine-tuned with a somewhat higher rate and lighter decay |
| ConvNeXt-Base | 8e-5 | 24 | 0.05 | Batch 24 so that the 88 M-parameter model fits in the 8 GB of the RTX 4060; the learning rate is scaled down with the batch |

### ConvNeXt (Tiny, Small, Base)

ConvNeXt (2022) is a classic CNN redesigned step by step with the ideas that made vision transformers strong.

```
image 3 × 224 × 224
 → stem: Conv 4×4, stride 4 ("patchify") → LayerNorm                         C × 56 × 56
 → stage 1: d1 ConvNeXt blocks, C channels                                   56 × 56
 → downsample (LayerNorm + Conv 2×2, stride 2) → stage 2: d2 blocks, 2C      28 × 28
 → downsample → stage 3: d3 blocks, 4C                                       14 × 14
 → downsample → stage 4: d4 blocks, 8C                                        7 × 7
 → global average pooling → LayerNorm → Linear(8C → 5)   ← the only new layer
```

**The ConvNeXt block** (residual, like ResFlowerNet's, but built differently):

```
x ─┬─► Depthwise Conv 7×7 ► LayerNorm ► Linear C→4C ► GELU ► Linear 4C→C ► × layer scale ► stochastic depth ─(+)─► out
   └───────────────────────────────────── shortcut ─────────────────────────────────────────────────────────┘
```

| Element | What it does |
|---|---|
| **Depthwise 7×7 convolution** | Every channel is filtered on its own, with a large 7×7 kernel: a wide view of the image at a low cost. It mixes information **across space** |
| **1×1 layers, 4× wider in the middle** (inverted bottleneck) | Mix information **across channels**; the wide middle gives capacity |
| **LayerNorm instead of BatchNorm, GELU instead of ReLU** | Taken from transformers; independent of the batch size |
| **Layer scale** | A learned per-channel factor, starting at 10⁻⁶, so each block starts almost as identity (same idea as our zero-initialised BN) |
| **Stochastic depth** | During training each block is skipped at random (only its shortcut is used); deeper blocks are skipped more often. A strong regulariser for deep networks |

**The three sizes** differ only in depth (blocks per stage) and width (channels):

| | Blocks per stage | Channels | Params | GFLOPs (224 px) | ImageNet top-1 | Stochastic depth |
|---|---|---|---|---|---|---|
| ConvNeXt-Tiny | 3-3-9-3 | 96 → 768 | 27.8 M | 4.5 | 82.5 % | 0.1 |
| **ConvNeXt-Small** | 3-3-**27**-3 | 96 → 768 | 49.5 M | 8.7 | 83.6 % | 0.4 |
| **ConvNeXt-Base** | 3-3-27-3 | **128 → 1024** | 87.6 M | 15.4 | 84.1 % | 0.5 |

Small = Tiny with three times as many blocks in stage 3, where most of the work happens (14 × 14 maps). Base = Small
made wider. Params are with our 5-class head; GFLOPs and ImageNet accuracy are torchvision's numbers.

### EfficientNetV2-S

A different family (2021): its layout was found by an **automated architecture search** that optimised accuracy and
training speed together.

```
image 3 × 224 × 224
 → stem: Conv 3×3, stride 2 (24) → BN → SiLU                                      112 × 112
 → 2 × Fused-MBConv, 24 ch      (expansion 1)                                     112 × 112
 → 4 × Fused-MBConv, 48 ch      (expansion 4, first stride 2)                      56 × 56
 → 4 × Fused-MBConv, 64 ch      (expansion 4, first stride 2)                      28 × 28
 → 6 × MBConv + SE, 128 ch      (expansion 4, first stride 2)                      14 × 14
 → 9 × MBConv + SE, 160 ch      (expansion 6)                                      14 × 14
 → 15 × MBConv + SE, 256 ch     (expansion 6, first stride 2)                       7 × 7
 → Conv 1×1 (1280) → global average pooling → Dropout 0.2 → Linear(1280 → 5)   ← the only new layer
```

| Element | What it does |
|---|---|
| **MBConv** (inverted residual) | 1×1 conv expands the channels (×4 or ×6) → depthwise 3×3 conv → **SE** → 1×1 conv projects back; plus a shortcut |
| **Fused-MBConv** | The 1×1 expansion and the depthwise 3×3 are replaced by one normal 3×3 conv. Faster on GPUs in the early, high-resolution stages |
| **Squeeze-and-excitation (SE)** | A tiny attention: the block averages each channel over the image, a 2-layer network turns these averages into a weight between 0 and 1 per channel, and the channels are rescaled. The network learns which features matter for this image |
| **BatchNorm + SiLU** (x · sigmoid(x)) | A smooth relative of ReLU |
| **Stochastic depth 0.2, dropout 0.2** | Regularisation, as in ConvNeXt |

20.2 M parameters (our head), 84.2 % ImageNet top-1 (at 384 px), the most accurate of the three on ImageNet and the
smallest.

### Results

| Fold | ConvNeXt-Tiny (lab4) | ConvNeXt-Small | EfficientNetV2-S | ConvNeXt-Base |
|---|---|---|---|---|
| 0 | 0.957 | 0.966 | 0.965 | 0.966 |
| 1 | 0.959 | **0.974** | 0.969 | 0.966 |
| 2 | 0.961 | 0.970 | 0.953 | **0.972** |
| 3 | 0.959 | 0.963 | 0.967 | **0.969** |
| 4 | 0.968 | **0.977** | 0.961 | 0.966 |
| **CV F1** | 0.961 ± 0.004 | **0.970 ± 0.005** | 0.963 ± 0.006 | 0.968 ± 0.003 |
| Params / disk | 27.8 M / 106 MB | 49.5 M / 189 MB | 20.2 M / 78 MB | 87.6 M / 334 MB |
| s / epoch | 8.7 | 13.4 | 8.9 | 20.8 |
| Time per fold | 1.7 min | 3.6 min | 2.4 min | 5.5 min |
| Best epoch (mean) | 4.0 | 7.8 | 9.6 | 8.8 |
| Test F1 (5 fold models) | 0.972 | 0.981 | **0.987** | 0.980 |

### What we learned

1. **ConvNeXt-Small beats Tiny on all 5 folds** (+0.9 points CV, 15 → 10 test errors). The deeper stage 3 helps.
2. **ConvNeXt-Base is not better than Small** (0.968 vs 0.970), with 1.8× the parameters and 1.5× the time. On
   3,119 images the extra width has nothing left to learn. The same lesson as lab4 Stage A and the scratch track.
3. **EfficientNetV2-S has the lowest CV of the new backbones but the best test score.** The test difference to Small
   is 3 images, within noise. Its real value shows in the ensemble (§5): it makes **different** mistakes from the
   ConvNeXts.
4. **The curves** ([ConvNeXt-Small](results/runs/P_convnext_small_224/curves.png)): train F1 reaches 1.0 after 4–5
   epochs, the validation loss flattens at epoch 5–8 and stays there. Fine-tuning converges in a few epochs because
   the features already exist. 9 of the 15 folds still had their best epoch at 9–12, so 2–3 more epochs might add a
   little.
5. **The hardest images:** of the 70 CV photos that all 58 lab4 models got wrong, ConvNeXt-Small and -Base get 56
   right, EfficientNetV2-S 49, Tiny 53 ([hardest_images_check.csv](results/analysis/hardest_images_check.csv)).

---

## 4. Test-time augmentation (TTA)

**What:** every validation or test image is classified twice, as it is and mirrored left to right, and the two
softmax outputs are averaged. A flower is the same flower in a mirror, so the two predictions should agree; where the
model is unsure, the average is often more reliable than either one.

**Result:**

| Model | CV F1 → with TTA | Test F1 → with TTA |
|---|---|---|
| lab4 `I_combined_128_long` | – | 0.874 → 0.877 |
| FlowerNet + recipe | 0.866 → 0.867 | 0.897 → 0.903 |
| ResFlowerNet 160 | 0.870 → 0.872 | 0.930 → 0.924 |
| ResFlowerNet-L 192 | 0.877 → 0.876 | 0.919 → 0.919 |
| ConvNeXt-Small | 0.970 → 0.969 | 0.981 → 0.979 |
| EfficientNetV2-S | 0.963 → 0.960 | 0.987 → 0.986 |
| ConvNeXt-Base | 0.968 → 0.969 | 0.980 → 0.982 |

**What we learned:** TTA changes the scores by −0.6 to +0.6 points, ≈ 0 on average. Every model was **trained** with
random horizontal flips, so it already gives (almost) the same answer for an image and its mirror. TTA only helps
with transformations the model has not been trained on. The ensembles use the TTA probabilities; leaving TTA out would
give the same picture.

---

## 5. Ensembles: how the models are put together

### Level 1: the 5 fold models of one family

Cross-validation trains every family 5 times, each time on a different 80 % of the CV images. On the test set we use
all 5 and **average their softmax outputs** (soft voting): each model gives a probability for each class, the 5
probabilities are averaged per class, and the class with the highest average wins. The 5 models make partly different
mistakes, so the average is more reliable than any one of them. In lab4 this added +2.6 points on the test set at no
extra training cost, and it is why every **test** number in this file is higher than the matching **CV** number (CV
scores one model per fold).

### Level 2: combining families

Different architectures make different mistakes, so averaging **across families** helps even more. A combination
is the average of the families' probabilities (each family already being the average of its 5 fold models):

```
P(class | image) = mean over families f of  [ mean over the 5 fold models of f of  softmax(model(image)) ]
prediction       = the class with the highest P
```

Every family counts equally, regardless of its size.

### How the members are chosen

With 4 families per track there are 15 possible combinations (4 single, 6 pairs, 4 triples, 1 of all four). For each,
the **out-of-fold** probabilities of its members are averaged and scored on all 3,119 CV images. The combination with
the highest OOF macro-F1 is the submission. Out-of-fold predictions come from models that never saw that image during
training, so this is a fair score, and the test set stays untouched until the end. All 30 combinations are in
[results/ensembles.csv](results/ensembles.csv).

### The two submissions

| | Scratch | Pretrained |
|---|---|---|
| Members | lab4 model + FlowerNet + recipe + ResFlowerNet 160 + ResFlowerNet-L | ConvNeXt-Small + EfficientNetV2-S + ConvNeXt-Base |
| Networks inside | 4 families × 5 folds = 20 | 3 × 5 = 15 |
| Total parameters | 112.5 M (5 × 22.5 M) | 786 M (5 × 157.2 M) |
| Best single family (OOF) | ResFlowerNet-L: 0.876 | ConvNeXt-Small: 0.969 |
| **Ensemble (OOF)** | **0.895** (+1.9) | **0.975** (+0.6) |
| **Test macro-F1** | **0.916** (accuracy 0.915) | **0.987** (accuracy 0.987) |
| Test errors | 47 / 551 (lab4: 69) | 7 / 551 (lab4: 15) |

### What we learned

1. **Combining different architectures beats making one model bigger.** In the scratch track the ensemble adds +1.9
   points CV over its best member, more than going from ResFlowerNet 160 to the large version (+0.7). In the pretrained
   track it adds +0.6, about as much as going from Tiny to Small.
2. **A weak member can still help.** The lab4 model is the weakest scratch family (0.840 OOF), yet the ensemble with
   it scores higher than without it (0.895 vs 0.892): its mistakes are different from those of the residual networks.
3. **But not every member helps.** ConvNeXt-Tiny is left out of the pretrained submission: every combination with
   it scores lower on CV than the chosen one.
4. **Averaging follows the majority.** Of the 70 hardest photos, ResFlowerNet-L alone gets 18 right, but the scratch
   ensemble only 8: when 3 of the 4 members agree on the wrong class, the average agrees too. The ensemble wins on
   the many images where the members disagree, not on the ones they all find hard.
5. **On the test set, some other choices score slightly higher** (ResFlowerNet 160 alone: 0.924 with TTA vs 0.916).
   The difference is 4–5 images, within the test noise, and picking a model by its test score would overfit the test
   set. The submission stays the CV choice.

### What the remaining errors are

| Scratch submission (47 errors) | Pretrained submission (7 errors) |
|---|---|
| tulips → roses 7, dandelion → tulips 6, roses → tulips 5, daisy → dandelion 5, the rest 1–3 each | 1 or 2 per class, no pattern |

Roses ↔ tulips is still the main confusion of the models trained from scratch, as in lab4. The pretrained ensemble
has almost no systematic error left; what remains is close to the label noise found in lab4 §9.

Confusion matrices: [scratch](results/final/scratch/test_cm.png), [pretrained](results/final/pretrained/test_cm.png).

---

## Summary: the boost at a glance

![quality vs training time](results/analysis/f1_vs_time.png)

| Step | What changed | Effect on CV macro-F1 | Cost |
|---|---|---|---|
| **New recipe** (§1) | AdamW + warm-up / cosine + label smoothing + MixUp / CutMix | **+2.7** (0.839 → 0.866) | same model; 2.0 min per fold (lab4: 2.3) |
| **ResFlowerNet** (§2) | residual blocks, global average pooling, 160 px | +0.4 (→ 0.870) | 6× params, 4× time |
| **ResFlowerNet-L** (§2) | wider, deeper, 192 px | +0.7 (→ 0.877) | 10× params, 8× time |
| **Scratch ensemble** (§5) | average of the 4 scratch families | **+1.9** (→ 0.895 OOF) | none (models exist) |
| **ConvNeXt-Small** (§3) | 3× deeper stage 3 than Tiny | +0.9 (0.961 → 0.970) | 1.8× params, 2× time |
| **ConvNeXt-Base, EfficientNetV2-S** (§3) | wider / different family | ±0 on their own | 1.5× / 0.7× Small's time |
| **Pretrained ensemble** (§5) | Small + EfficientNetV2-S + Base | **+0.6** (→ 0.975 OOF) | none (models exist) |
| **TTA** (§4) | flip at test time | ≈ 0 | 2× prediction time |

**Final result** (test set, used once):

| | lab4 | Boost |
|---|---|---|
| Trained from scratch | 0.874 (69 errors) | **0.916** (47 errors) |
| Pretrained | 0.972 (15 errors) | **0.987** (7 errors) |

**Overall:** for models trained from scratch, **how** a network is trained mattered more than its size, and averaging
different networks beat making one bigger. For pretrained models, a moderately larger backbone and a mix of two
architecture families gave the last points; the largest backbone did not. Which of the two numbers counts for the
bonus depends on whether the instructor accepts pretrained models.
