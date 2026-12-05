# Point-Supervised Remote Sensing Segmentation

A reproducible PyTorch study of road segmentation in aerial imagery with sparse pixel annotations. The project investigates how annotation density and class-aware point sampling affect a compact U-Net trained with partial cross-entropy (pCE).

![Python](https://img.shields.io/badge/Python-3.13-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-EE4C2C) ![Task](https://img.shields.io/badge/Task-Semantic%20Segmentation-555)

[Technical report](technical_report_real.pdf) · [Experiment results](results_real/summary.csv) · [Run-level data](results_real/runs.csv) · [Source code](experiment.py)

## Project overview

Dense segmentation masks are expensive to annotate. This study simulates sparse point annotations from existing binary road masks and measures the trade-off between label budget and road detection performance. The model predicts a class for every pixel, but only annotated training pixels contribute directly to the loss.

| Real image-mask pairs | Configurations | Training runs | Training epochs |
| ---: | ---: | ---: | ---: |
| 199 | 5 | 15 | 300 |

This is an exploratory, AI-assisted research implementation, not a production-ready or state-of-the-art segmentation system. The results below were measured by executing the training pipeline on real aerial imagery.

## Method

```mermaid
flowchart TD
    A[RGB aerial imagery] --> B[Resize and normalize]
    M[Dense reference masks] --> S[Fixed random point sampling]
    B --> U[Compact U-Net]
    U --> L[Partial cross-entropy]
    S --> L
    L --> T[AdamW parameter updates]
    U --> V[Dense validation masks: checkpoint selection]
    V --> E[Held-out dense test masks: evaluation]
```

### Partial cross-entropy

Let $\Omega_L$ be the annotated pixel set and $p_{i,c}$ the predicted probability of class $c$ at pixel $i$. The objective is

$$
\mathcal{L}_{\mathrm{pCE}}=-\frac{1}{|\Omega_L|}\sum_{i\in\Omega_L}\log p_{i,y_i}.
$$

Unlabeled pixels are encoded as `255` and excluded from the reduction. Empty annotation masks return a differentiable zero. When every pixel is annotated, the loss reduces to ordinary cross-entropy.

```python
def partial_cross_entropy(logits, target):
    valid = target != 255
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(
        logits, target, ignore_index=255, reduction='sum'
    ) / valid.sum()
```

The included tests verify numerical equivalence on labeled pixels, zero gradient at unlabeled logits, empty-mask handling, dense CE equivalence, sampling correctness and the network output shape.

### Model architecture

The compact U-Net uses two downsampling stages, channel widths 8/16/32, convolutional blocks with GroupNorm and ReLU, transposed-convolution upsampling, skip connections and a two-channel output head for background and road logits. It is trained from scratch.

### Point sampling

- **Uniform:** sample pixels uniformly without replacement.
- **Class-balanced:** sample approximately equal numbers of background and road pixels where available, then fill quota shortfalls from remaining valid pixels.
- Points are fixed per image for each run. The 32- and 256-point budgets are sampled independently rather than nested.

![Simulated point annotations](results_real/points.png)

*Example training image, dense reference mask and two 32-point annotation strategies.*

## Dataset and experimental setup

The data source is a third-party [Massachusetts Roads subset](https://github.com/parth1620/Road_seg_dataset), based on the aerial road-labeling dataset by Volodymyr Mnih. The downloaded archive yielded 199 matching pairs. The exact upstream revision was not recorded.

| Setting | Value |
| --- | --- |
| Train / validation / test | 139 / 30 / 30 images |
| Image size | 128 × 128 RGB |
| Classes | Background (0), road (1) |
| RGB / mask resizing | Bilinear / nearest neighbor |
| Point budgets | 32 and 256 per image |
| Optimizer | AdamW, learning rate 0.002 |
| Batch size / epochs | 8 / 20 per run |
| Seeds | 11, 22, 33 |
| Device | CPU, four PyTorch threads |
| Checkpoint selection | Highest validation mIoU |
| Evaluation | Pooled pixel confusion matrices on held-out test images |

The deterministic split is recorded in [`split.json`](results_real/split.json). Inferred source-group identifiers do not overlap between partitions; geographic independence has not been established. Dense validation and test masks remain available for evaluation. Training on sparse configurations uses only the sampled labels in the loss.

### Research questions

1. Does increasing annotation density from 32 to 256 points improve road segmentation?
2. Does class-balanced point sampling improve road detection compared with uniform sampling under the same point budget?

Four sparse configurations and an unweighted dense CE reference were evaluated under the same architecture, split and training budget across three seeds.

## Measured results

Mean ± sample standard deviation across three seeds; scores are percentages and standard deviations are percentage points.

| Configuration | Labeled pixels | mIoU (%) | Road IoU (%) | Road F1 (%) | Accuracy (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform 32 | 0.1953% | 48.21 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 96.43 |
| Uniform 256 | 1.5625% | 48.21 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 96.43 |
| Balanced 32 | 0.1953% | 40.81 ± 2.22 | 8.57 ± 0.96 | 15.77 ± 1.63 | 73.72 |
| **Balanced 256** | **1.5625%** | 47.03 ± 1.14 | **12.42 ± 0.95** | **22.09 ± 1.49** | 82.10 |
| Dense CE | 100% | 48.21 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 96.43 |

![Comparison of test mIoU and road IoU](results_real/metrics.png)

### Findings

- Under balanced sampling, increasing the point budget eightfold increased mean road IoU by 3.86 percentage points (about 45% relative) and mean road F1 by 6.32 percentage points.
- At the 256-point budget, balanced sampling achieved nonzero road detection, unlike uniform sampling, with 98.44% fewer directly labeled training pixels than dense supervision (64 times fewer). This is a pixel-label count, not a measured reduction in human annotation time.
- Both uniform configurations and the unweighted dense baseline selected checkpoints predicting only background. Their high accuracy reflects class imbalance, not successful road segmentation. Balanced 256 has the best road-specific metrics, not the highest mIoU.
- Balanced 256 still overpredicts roads. The results are descriptive for this split and setup; no statistical significance or superiority to a tuned dense baseline is established.

### Qualitative predictions

![Predicted road masks and reference](results_real/predictions.png)

*First test image, seed 11: reference mask and predictions from all five configurations. This single example is illustrative, not a representative evaluation by itself.*

## Reproduce the experiments

Recorded environment: Windows, Python 3.13.7, PyTorch 2.15.0+cpu, NumPy 2.5.5, Pillow 13.0.0, Matplotlib 3.11.2, ReportLab 5.1.3; Intel Core i7-1165G7, approximately 16 GB RAM. CUDA is selected automatically if available. Exact numerical agreement across software versions and hardware is not guaranteed.

### 1. Environment setup (Windows CMD)

From the repository root:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python experiment.py --test-only
```

`requirements-lock.txt` records the original installed package versions. Use the appropriate PyTorch package index for your device; the lock includes a CPU-specific PyTorch build. On Linux/macOS activate with `source .venv/bin/activate` and use the platform-appropriate PyTorch installation.

### 2. Obtain the data

Download the [upstream master ZIP](https://github.com/parth1620/Road_seg_dataset/archive/refs/heads/master.zip) and extract the `images` and `masks` directories into `data/Road_seg_dataset/`, or run:

```cmd
git clone --depth 1 https://github.com/parth1620/Road_seg_dataset.git data/Road_seg_dataset
```

The loader requires matching image and mask filename stems. The raw dataset is not included. Follow upstream dataset terms; a future download may differ from the original archive.

### 3. Run training and generate a report

Use a new output directory to preserve the committed measurements:

```cmd
python -u experiment.py --dataset real --data-dir data/Road_seg_dataset --output results_reproduction --size 128 --epochs 20 --batch-size 8 --threads 4 --seeds 11 22 33
python make_report.py results_reproduction --output technical_report_reproduction.pdf
```

Optional offline smoke test (synthetic data only, not benchmark evidence):

```cmd
python experiment.py --dataset synthetic --output results_synthetic --size 64 --epochs 6 --seeds 11 22 --synthetic-count 48
```

## Repository layout

```text
.
├── experiment.py                 # Data, pCE, U-Net, training, tests, evaluation
├── make_report.py                # PDF report generator
├── requirements.txt              # Dependency ranges
├── requirements-lock.txt         # Recorded environment
├── technical_report_real.pdf     # Report of the measured experiments
└── results_real/
    ├── results.json              # Settings and full results
    ├── runs.csv                  # 15 individual run records
    ├── summary.csv               # Aggregated statistics
    ├── split.json                # Dataset split manifest
    ├── metrics.png               # Quantitative comparison
    ├── points.png                # Point annotation illustration
    ├── predictions.png           # Qualitative comparison
    └── <configuration>_seed<seed>/
        ├── model.pt              # Best validation checkpoint (state dictionary)
        ├── history.json          # 20 epochs of training/validation history
        └── prediction.npy        # Predicted mask for the first test image
```

## Limitations and next steps

- Rare road pixels and majority-class collapse in unweighted training; investigate class-weighted CE, Dice-based objectives and a stronger dense baseline.
- Low precision and modest road IoU; investigate validation-only threshold selection, longer training and higher-resolution image tiles.
- Blank regions in some imagery and possible geographic dependence; validate coverage and use a verified geographic split.
- Simulated points and dense validation do not reproduce all costs or biases of real human point annotations.
- Three seeds on one split quantify limited run-to-run variation, not generalization across geographic regions.

## References and attribution

- Mnih, V. (2013). *Machine Learning for Aerial Image Labeling*. University of Toronto. [Dataset and research](https://www.cs.toronto.edu/~vmnih/data/).
- [Third-party Massachusetts Roads subset](https://github.com/parth1620/Road_seg_dataset).
- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597).

The implementation and documentation were developed with AI assistance, and the experiments were executed and checked locally. Dataset imagery and derived visualizations remain subject to applicable upstream terms. No redistribution license for third-party material is asserted by this repository.
