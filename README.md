# A Geometric Lens on Cross-Corpus Transferability for Speech Deepfake Detection

Viola Negroni, Mattia Tamiazzo, Paolo Bestagini, Simone Milani, Massimo Iuliani, Marco Fontani, Stefano Tubaro

This repository contains the code and the full results of the paper. We show that the cross-corpus transferability of a speech deepfake detector built on a frozen SSL backbone can be diagnosed directly from its embedding space. A closed-form Linear Discriminant Analysis (LDA) probe gives two interpretable quantities, **direction alignment** and **transfer gap**, that sort every source→target pair into one of four transfer regimes.

> **Quick links:** [Proxy validation](#1-geometric-proxy-validation) · [Transfer regimes](#2-transfer-regimes) · [Full EER matrices and pairwise diagnostics](#3-full-eer-matrices-and-pairwise-diagnostics) · [Robustness](#4-robustness-analysis) · [Reproducing](#reproducing-the-results)

---

## Results

**Setup.** Six frozen SSL backbones (`w2v-base`, `w2v-large`, `xlsr`, `wavlm-base`, `wavlm-large`, `hubert-base`), five source corpora with a training split (ASVspoof 2019, ASVspoof 5, SpoofCeleb, DiffSSD, FakeOrReal) and seven target corpora (the same five plus In-the-Wild and MLAAD). Each backbone thus gives N = 30 cross-corpus source→target pairs.

| Quantity | Definition |
|---|---|
| **DD-EER**(A, B) | EER on target B of a linear probe *trained* on source A (data-driven) |
| **SS-EER**(A, B) | EER on target B of the projection onto the Fisher LDA direction w<sub>A</sub> of source A (statistical) |
| **Direction alignment**(A, B) | Cosine similarity w<sub>A</sub><sup>⊤</sup>w<sub>B</sub>, with w<sub>B</sub> estimated on B standardized with A's statistics |
| **Transfer gap**(A→B) | SS-EER(A, A) − SS-EER(A, B), in EER points (≈ 0: little loss; strongly negative: large loss) |

All values are in % unless stated otherwise.

### 1. Geometric proxy validation

The closed-form SS-EER ranks source→target pairs consistently with the trained detector's DD-EER, for every backbone (Fig. 1, Table 3).

<p align="center"><img src="results/figures/fig1_ss_vs_dd_eer.png" width="420"></p>

| Backbone | N | Spearman ρ | p-value | Median alignment | Median gap |
|---|---|---|---|---|---|
| `w2v-base` | 30 | 0.871 | < 0.001 | 0.159 | -22.38 |
| `w2v-large` | 30 | 0.693 | < 0.001 | 0.137 | -22.17 |
| `xlsr` | 30 | 0.713 | < 0.001 | 0.243 | -13.26 |
| `wavlm-base` | 30 | 0.962 | < 0.001 | 0.132 | -19.73 |
| `wavlm-large` | 30 | 0.934 | < 0.001 | 0.159 | -17.46 |
| `hubert-base` | 30 | 0.939 | < 0.001 | 0.185 | -20.08 |

*p-values: two-sided permutation test (10 000 permutations). The medians are the per-backbone thresholds that define the regimes below.*

### 2. Transfer regimes

A per-backbone median split on direction alignment and transfer gap yields four regimes (Fig. 2):

| | Low transfer gap (large loss) | High transfer gap (small loss) |
|---|---|---|
| **High alignment** | 🟠 **IO** – Intrinsic Overlap: the target resists separation even along an aligned axis | 🟢 **CT** – Clean Transfer: the source direction generalizes |
| **Low alignment** | 🔴 **AM** – Axis Mismatch: the source direction is wrong for this target | ⚪ **CoT** – Coincidental Transfer: transfer succeeds despite a dissimilar axis |

<p align="center"><img src="results/figures/fig2_transfer_regimes.png" width="100%"></p>

### 3. Full EER matrices and pairwise diagnostics

Click on a backbone to expand. Rows are source corpora (training), columns are target corpora (evaluation); in-domain pairs (diagonal) are in *italics*. The regime table gives the label of each pair, followed by its direction alignment and transfer gap.

<!-- w2v-base -->
<details>
<summary><b><code>w2v-base</code></b></summary>

**DD-EER / SS-EER (%)** — diagonal: in-domain

| Source \ Target | ASVspoof 2019 | ASVspoof 5 | SpoofCeleb | DiffSSD | FakeOrReal | In-the-Wild | MLAAD |
|---|---|---|---|---|---|---|---|
| **ASVspoof 2019** | *7.04 / 5.85* | 29.16 / 31.05 | 39.90 / 38.52 | 56.19 / 58.49 | 31.47 / 37.61 | 29.62 / 35.56 | 42.82 / 44.43 |
| **ASVspoof 5** | 24.42 / 23.14 | *25.59 / 29.66* | 27.12 / 26.43 | 28.18 / 24.61 | 45.38 / 46.92 | 34.61 / 36.47 | 47.23 / 41.57 |
| **SpoofCeleb** | 25.19 / 28.19 | 27.11 / 26.29 | *14.08 / 13.99* | 32.92 / 30.03 | 32.88 / 21.39 | 33.55 / 17.94 | 48.01 / 49.62 |
| **DiffSSD** | 44.46 / 47.01 | 45.74 / 41.24 | 53.59 / 48.60 | *14.29 / 15.92* | 52.54 / 52.30 | 28.51 / 30.90 | 37.83 / 35.47 |
| **FakeOrReal** | 16.95 / 15.24 | 31.87 / 29.01 | 51.82 / 44.21 | 28.86 / 30.20 | *2.08 / 1.63* | 21.92 / 18.91 | 45.33 / 44.15 |

**Transfer regime** — alignment, gap

| Source \ Target | ASVspoof 2019 | ASVspoof 5 | SpoofCeleb | DiffSSD | FakeOrReal | In-the-Wild | MLAAD |
|---|---|---|---|---|---|---|---|
| **ASVspoof 2019** | — | 🔴 AM<br><sub>0.14, -25.2</sub> | 🔴 AM<br><sub>0.09, -32.7</sub> | 🔴 AM<br><sub>0.02, -52.6</sub> | 🟠 IO<br><sub>0.21, -31.8</sub> | 🔴 AM<br><sub>0.12, -29.7</sub> | 🔴 AM<br><sub>0.05, -38.6</sub> |
| **ASVspoof 5** | 🟢 CT<br><sub>0.20, 6.5</sub> | — | 🟢 CT<br><sub>0.32, 3.2</sub> | 🟢 CT<br><sub>0.40, 5.1</sub> | ⚪ CoT<br><sub>0.10, -17.3</sub> | ⚪ CoT<br><sub>0.15, -6.8</sub> | 🟢 CT<br><sub>0.23, -11.9</sub> |
| **SpoofCeleb** | ⚪ CoT<br><sub>0.08, -14.2</sub> | 🟢 CT<br><sub>0.37, -12.3</sub> | — | 🟢 CT<br><sub>0.20, -16.0</sub> | 🟢 CT<br><sub>0.17, -7.4</sub> | 🟢 CT<br><sub>0.28, -3.9</sub> | 🟠 IO<br><sub>0.16, -35.6</sub> |
| **DiffSSD** | 🔴 AM<br><sub>0.00, -31.1</sub> | 🟠 IO<br><sub>0.36, -25.3</sub> | 🟠 IO<br><sub>0.18, -32.7</sub> | — | 🔴 AM<br><sub>0.02, -36.4</sub> | ⚪ CoT<br><sub>0.06, -15.0</sub> | ⚪ CoT<br><sub>0.15, -19.6</sub> |
| **FakeOrReal** | ⚪ CoT<br><sub>0.11, -13.6</sub> | 🟠 IO<br><sub>0.22, -27.4</sub> | 🟠 IO<br><sub>0.17, -42.6</sub> | 🔴 AM<br><sub>0.07, -28.6</sub> | — | 🟢 CT<br><sub>0.20, -17.3</sub> | 🔴 AM<br><sub>0.04, -42.5</sub> |

</details>

<!-- w2v-large -->
<details>
<summary><b><code>w2v-large</code></b></summary>

**DD-EER / SS-EER (%)** — diagonal: in-domain

| Source \ Target | ASVspoof 2019 | ASVspoof 5 | SpoofCeleb | DiffSSD | FakeOrReal | In-the-Wild | MLAAD |
|---|---|---|---|---|---|---|---|
| **ASVspoof 2019** | *8.23 / 5.47* | 26.86 / 24.74 | 34.05 / 37.41 | 52.13 / 50.99 | 28.30 / 8.86 | 39.78 / 33.25 | 42.37 / 40.42 |
| **ASVspoof 5** | 27.80 / 16.45 | *25.18 / 18.01* | 33.98 / 29.37 | 35.58 / 24.27 | 63.65 / 42.77 | 38.90 / 33.24 | 43.46 / 34.97 |
| **SpoofCeleb** | 33.03 / 23.26 | 31.67 / 28.82 | *28.09 / 17.52* | 60.84 / 43.64 | 49.81 / 19.45 | 46.60 / 22.12 | 55.64 / 51.86 |
| **DiffSSD** | 37.22 / 36.61 | 44.10 / 31.23 | 53.06 / 37.90 | *20.07 / 14.72* | 53.25 / 52.14 | 40.07 / 37.17 | 40.11 / 41.92 |
| **FakeOrReal** | 30.52 / 10.99 | 47.66 / 29.01 | 63.47 / 46.63 | 45.45 / 32.65 | *4.01 / 1.71* | 31.70 / 21.20 | 37.83 / 38.11 |

**Transfer regime** — alignment, gap

| Source \ Target | ASVspoof 2019 | ASVspoof 5 | SpoofCeleb | DiffSSD | FakeOrReal | In-the-Wild | MLAAD |
|---|---|---|---|---|---|---|---|
| **ASVspoof 2019** | — | ⚪ CoT<br><sub>0.06, -19.3</sub> | 🟠 IO<br><sub>0.16, -31.9</sub> | 🔴 AM<br><sub>0.03, -45.5</sub> | 🟢 CT<br><sub>0.29, -3.4</sub> | 🔴 AM<br><sub>0.06, -27.8</sub> | 🔴 AM<br><sub>0.13, -35.0</sub> |
| **ASVspoof 5** | 🟢 CT<br><sub>0.23, 1.6</sub> | — | 🟢 CT<br><sub>0.28, -11.4</sub> | 🟢 CT<br><sub>0.30, -6.3</sub> | 🟠 IO<br><sub>0.16, -24.8</sub> | ⚪ CoT<br><sub>0.12, -15.2</sub> | 🟢 CT<br><sub>0.17, -17.0</sub> |
| **SpoofCeleb** | ⚪ CoT<br><sub>0.08, -5.7</sub> | 🟢 CT<br><sub>0.32, -11.3</sub> | — | 🔴 AM<br><sub>0.12, -26.1</sub> | 🟢 CT<br><sub>0.23, -1.9</sub> | 🟢 CT<br><sub>0.25, -4.6</sub> | 🔴 AM<br><sub>0.13, -34.3</sub> |
| **DiffSSD** | ⚪ CoT<br><sub>0.04, -21.9</sub> | 🟢 CT<br><sub>0.33, -16.5</sub> | 🔴 AM<br><sub>0.12, -23.2</sub> | — | 🔴 AM<br><sub>0.05, -37.4</sub> | 🟠 IO<br><sub>0.14, -22.4</sub> | 🔴 AM<br><sub>0.12, -27.2</sub> |
| **FakeOrReal** | ⚪ CoT<br><sub>0.11, -9.3</sub> | 🟠 IO<br><sub>0.28, -27.3</sub> | 🟠 IO<br><sub>0.25, -44.9</sub> | 🔴 AM<br><sub>0.10, -30.9</sub> | — | 🟢 CT<br><sub>0.24, -19.5</sub> | 🔴 AM<br><sub>0.09, -36.4</sub> |

</details>

<!-- xlsr -->
<details>
<summary><b><code>xlsr</code></b></summary>

**DD-EER / SS-EER (%)** — diagonal: in-domain

| Source \ Target | ASVspoof 2019 | ASVspoof 5 | SpoofCeleb | DiffSSD | FakeOrReal | In-the-Wild | MLAAD |
|---|---|---|---|---|---|---|---|
| **ASVspoof 2019** | *2.04 / 3.28* | 15.52 / 16.37 | 30.57 / 28.92 | 23.28 / 19.62 | 8.85 / 5.54 | 27.36 / 32.73 | 31.68 / 32.26 |
| **ASVspoof 5** | 13.96 / 15.43 | *11.59 / 12.26* | 21.82 / 14.02 | 19.00 / 11.82 | 36.10 / 22.37 | 23.61 / 14.92 | 29.23 / 20.60 |
| **SpoofCeleb** | 32.84 / 13.48 | 14.47 / 13.65 | *16.21 / 4.83* | 30.75 / 20.07 | 31.28 / 16.29 | 28.03 / 14.55 | 41.55 / 32.98 |
| **DiffSSD** | 10.25 / 15.10 | 18.58 / 18.28 | 35.12 / 25.42 | *13.71 / 4.74* | 30.95 / 23.06 | 20.58 / 13.19 | 29.98 / 21.55 |
| **FakeOrReal** | 12.10 / 6.42 | 21.22 / 14.87 | 40.99 / 29.81 | 24.11 / 20.04 | *3.69 / 0.23* | 23.48 / 13.67 | 34.17 / 34.44 |

**Transfer regime** — alignment, gap

| Source \ Target | ASVspoof 2019 | ASVspoof 5 | SpoofCeleb | DiffSSD | FakeOrReal | In-the-Wild | MLAAD |
|---|---|---|---|---|---|---|---|
| **ASVspoof 2019** | — | ⚪ CoT<br><sub>0.22, -13.1</sub> | 🔴 AM<br><sub>0.22, -25.6</sub> | 🔴 AM<br><sub>0.13, -16.3</sub> | ⚪ CoT<br><sub>0.22, -2.3</sub> | 🔴 AM<br><sub>0.04, -29.4</sub> | 🔴 AM<br><sub>0.15, -29.0</sub> |
| **ASVspoof 5** | 🟢 CT<br><sub>0.31, -3.2</sub> | — | 🟢 CT<br><sub>0.45, -1.8</sub> | 🟢 CT<br><sub>0.48, 0.4</sub> | ⚪ CoT<br><sub>0.22, -10.1</sub> | 🟢 CT<br><sub>0.29, -2.7</sub> | 🟢 CT<br><sub>0.39, -8.3</sub> |
| **SpoofCeleb** | 🟢 CT<br><sub>0.24, -8.6</sub> | 🟢 CT<br><sub>0.45, -8.8</sub> | — | 🟠 IO<br><sub>0.40, -15.2</sub> | 🟢 CT<br><sub>0.28, -11.5</sub> | 🟢 CT<br><sub>0.34, -9.7</sub> | 🟠 IO<br><sub>0.26, -28.1</sub> |
| **DiffSSD** | ⚪ CoT<br><sub>0.22, -10.4</sub> | 🟠 IO<br><sub>0.47, -13.5</sub> | 🟠 IO<br><sub>0.37, -20.7</sub> | — | 🔴 AM<br><sub>0.12, -18.3</sub> | ⚪ CoT<br><sub>0.24, -8.4</sub> | 🟠 IO<br><sub>0.38, -16.8</sub> |
| **FakeOrReal** | ⚪ CoT<br><sub>0.20, -6.2</sub> | 🔴 AM<br><sub>0.23, -14.6</sub> | 🟠 IO<br><sub>0.26, -29.6</sub> | 🔴 AM<br><sub>0.16, -19.8</sub> | — | 🔴 AM<br><sub>0.23, -13.4</sub> | 🔴 AM<br><sub>0.11, -34.2</sub> |

</details>

<!-- wavlm-base -->
<details>
<summary><b><code>wavlm-base</code></b></summary>

**DD-EER / SS-EER (%)** — diagonal: in-domain

| Source \ Target | ASVspoof 2019 | ASVspoof 5 | SpoofCeleb | DiffSSD | FakeOrReal | In-the-Wild | MLAAD |
|---|---|---|---|---|---|---|---|
| **ASVspoof 2019** | *7.26 / 10.07* | 20.71 / 24.57 | 36.28 / 40.85 | 47.95 / 51.32 | 10.36 / 16.77 | 25.33 / 30.39 | 37.44 / 37.82 |
| **ASVspoof 5** | 13.65 / 13.66 | *14.77 / 16.06* | 34.50 / 36.21 | 25.96 / 31.10 | 30.99 / 30.71 | 26.85 / 28.65 | 39.58 / 39.80 |
| **SpoofCeleb** | 13.95 / 20.84 | 22.15 / 26.94 | *20.17 / 25.73* | 40.33 / 42.08 | 23.33 / 33.66 | 26.67 / 27.21 | 41.69 / 43.88 |
| **DiffSSD** | 30.15 / 35.74 | 27.01 / 28.57 | 46.56 / 50.01 | *8.34 / 9.26* | 33.70 / 35.38 | 31.89 / 33.14 | 42.49 / 43.13 |
| **FakeOrReal** | 17.62 / 17.42 | 22.13 / 22.82 | 41.93 / 43.28 | 29.49 / 33.37 | *0.92 / 1.21* | 18.82 / 18.79 | 44.46 / 43.49 |

**Transfer regime** — alignment, gap

| Source \ Target | ASVspoof 2019 | ASVspoof 5 | SpoofCeleb | DiffSSD | FakeOrReal | In-the-Wild | MLAAD |
|---|---|---|---|---|---|---|---|
| **ASVspoof 2019** | — | ⚪ CoT<br><sub>0.08, -14.5</sub> | 🔴 AM<br><sub>0.11, -30.8</sub> | 🔴 AM<br><sub>0.04, -41.2</sub> | 🟢 CT<br><sub>0.21, -6.7</sub> | 🔴 AM<br><sub>0.08, -20.3</sub> | 🟠 IO<br><sub>0.13, -27.7</sub> |
| **ASVspoof 5** | 🟢 CT<br><sub>0.25, 2.4</sub> | — | 🟠 IO<br><sub>0.26, -20.1</sub> | 🟢 CT<br><sub>0.27, -15.0</sub> | 🟢 CT<br><sub>0.16, -14.6</sub> | 🟢 CT<br><sub>0.18, -12.6</sub> | 🟠 IO<br><sub>0.19, -23.7</sub> |
| **SpoofCeleb** | ⚪ CoT<br><sub>0.11, 4.9</sub> | 🟢 CT<br><sub>0.18, -1.2</sub> | — | ⚪ CoT<br><sub>0.09, -16.4</sub> | ⚪ CoT<br><sub>0.10, -7.9</sub> | 🟢 CT<br><sub>0.21, -1.5</sub> | ⚪ CoT<br><sub>0.09, -18.2</sub> |
| **DiffSSD** | 🔴 AM<br><sub>0.08, -26.5</sub> | 🟢 CT<br><sub>0.34, -19.3</sub> | 🔴 AM<br><sub>0.11, -40.8</sub> | — | 🔴 AM<br><sub>0.05, -26.1</sub> | 🔴 AM<br><sub>0.08, -23.9</sub> | 🔴 AM<br><sub>0.13, -33.9</sub> |
| **FakeOrReal** | 🟢 CT<br><sub>0.18, -16.2</sub> | 🟠 IO<br><sub>0.21, -21.6</sub> | 🟠 IO<br><sub>0.22, -42.1</sub> | 🔴 AM<br><sub>0.07, -32.2</sub> | — | 🟢 CT<br><sub>0.24, -17.6</sub> | 🔴 AM<br><sub>0.10, -42.3</sub> |

</details>

<!-- wavlm-large -->
<details>
<summary><b><code>wavlm-large</code></b></summary>

**DD-EER / SS-EER (%)** — diagonal: in-domain

| Source \ Target | ASVspoof 2019 | ASVspoof 5 | SpoofCeleb | DiffSSD | FakeOrReal | In-the-Wild | MLAAD |
|---|---|---|---|---|---|---|---|
| **ASVspoof 2019** | *2.45 / 3.09* | 18.02 / 20.95 | 26.01 / 31.53 | 35.85 / 32.90 | 5.58 / 5.25 | 17.31 / 22.54 | 34.81 / 36.04 |
| **ASVspoof 5** | 14.43 / 12.69 | *9.74 / 9.58* | 21.81 / 20.78 | 20.30 / 22.06 | 26.40 / 25.33 | 16.13 / 16.54 | 28.35 / 24.45 |
| **SpoofCeleb** | 15.50 / 20.23 | 16.84 / 20.76 | *11.52 / 13.69* | 28.85 / 35.23 | 18.85 / 20.84 | 9.77 / 14.68 | 32.60 / 36.22 |
| **DiffSSD** | 19.58 / 20.94 | 16.63 / 21.76 | 38.29 / 40.49 | *3.62 / 4.71* | 25.63 / 27.34 | 26.52 / 28.85 | 29.53 / 29.85 |
| **FakeOrReal** | 12.30 / 10.19 | 17.99 / 18.84 | 30.01 / 28.10 | 29.34 / 29.50 | *0.14 / 0.09* | 12.46 / 12.64 | 38.57 / 33.90 |

**Transfer regime** — alignment, gap

| Source \ Target | ASVspoof 2019 | ASVspoof 5 | SpoofCeleb | DiffSSD | FakeOrReal | In-the-Wild | MLAAD |
|---|---|---|---|---|---|---|---|
| **ASVspoof 2019** | — | 🔴 AM<br><sub>0.13, -17.9</sub> | 🔴 AM<br><sub>0.13, -28.4</sub> | 🔴 AM<br><sub>0.07, -29.8</sub> | 🟢 CT<br><sub>0.22, -2.2</sub> | 🟠 IO<br><sub>0.17, -19.5</sub> | 🔴 AM<br><sub>0.11, -33.0</sub> |
| **ASVspoof 5** | 🟢 CT<br><sub>0.29, -3.1</sub> | — | 🟢 CT<br><sub>0.34, -11.2</sub> | 🟢 CT<br><sub>0.25, -12.5</sub> | 🟢 CT<br><sub>0.18, -15.8</sub> | 🟢 CT<br><sub>0.20, -7.0</sub> | 🟢 CT<br><sub>0.23, -14.9</sub> |
| **SpoofCeleb** | ⚪ CoT<br><sub>0.11, -6.5</sub> | 🟢 CT<br><sub>0.28, -7.1</sub> | — | 🔴 AM<br><sub>0.11, -21.5</sub> | ⚪ CoT<br><sub>0.12, -7.1</sub> | 🟢 CT<br><sub>0.24, -1.0</sub> | 🟠 IO<br><sub>0.18, -22.5</sub> |
| **DiffSSD** | ⚪ CoT<br><sub>0.12, -16.2</sub> | 🟢 CT<br><sub>0.31, -17.1</sub> | 🔴 AM<br><sub>0.15, -35.8</sub> | — | 🔴 AM<br><sub>0.04, -22.6</sub> | 🔴 AM<br><sub>0.06, -24.1</sub> | 🟠 IO<br><sub>0.19, -25.1</sub> |
| **FakeOrReal** | ⚪ CoT<br><sub>0.11, -10.1</sub> | 🔴 AM<br><sub>0.15, -18.7</sub> | 🟠 IO<br><sub>0.20, -28.0</sub> | 🔴 AM<br><sub>0.05, -29.4</sub> | — | 🟢 CT<br><sub>0.22, -12.6</sub> | 🔴 AM<br><sub>0.06, -33.8</sub> |

</details>

<!-- hubert-base -->
<details>
<summary><b><code>hubert-base</code></b></summary>

**DD-EER / SS-EER (%)** — diagonal: in-domain

| Source \ Target | ASVspoof 2019 | ASVspoof 5 | SpoofCeleb | DiffSSD | FakeOrReal | In-the-Wild | MLAAD |
|---|---|---|---|---|---|---|---|
| **ASVspoof 2019** | *6.04 / 8.02* | 21.80 / 26.67 | 32.87 / 37.69 | 47.05 / 40.93 | 14.78 / 22.55 | 26.14 / 31.82 | 43.34 / 42.34 |
| **ASVspoof 5** | 12.31 / 10.94 | *14.98 / 16.74* | 26.96 / 28.01 | 25.69 / 25.00 | 32.74 / 27.47 | 23.84 / 22.19 | 38.31 / 35.01 |
| **SpoofCeleb** | 18.42 / 24.44 | 21.27 / 21.53 | *17.31 / 18.72* | 31.33 / 32.38 | 14.65 / 11.50 | 16.55 / 23.49 | 43.91 / 42.75 |
| **DiffSSD** | 23.53 / 22.38 | 31.14 / 30.71 | 46.98 / 44.58 | *8.50 / 9.21* | 34.14 / 33.13 | 29.27 / 33.90 | 34.85 / 37.31 |
| **FakeOrReal** | 15.32 / 16.47 | 25.82 / 25.77 | 35.33 / 37.31 | 31.38 / 31.29 | *0.32 / 0.37* | 19.21 / 22.34 | 43.91 / 42.26 |

**Transfer regime** — alignment, gap

| Source \ Target | ASVspoof 2019 | ASVspoof 5 | SpoofCeleb | DiffSSD | FakeOrReal | In-the-Wild | MLAAD |
|---|---|---|---|---|---|---|---|
| **ASVspoof 2019** | — | ⚪ CoT<br><sub>0.09, -18.6</sub> | 🔴 AM<br><sub>0.07, -29.7</sub> | 🔴 AM<br><sub>0.05, -32.9</sub> | 🟢 CT<br><sub>0.21, -14.5</sub> | 🔴 AM<br><sub>0.13, -23.8</sub> | 🔴 AM<br><sub>0.06, -34.3</sub> |
| **ASVspoof 5** | 🟢 CT<br><sub>0.31, 5.8</sub> | — | 🟢 CT<br><sub>0.37, -11.3</sub> | 🟢 CT<br><sub>0.35, -8.3</sub> | ⚪ CoT<br><sub>0.18, -10.7</sub> | 🟢 CT<br><sub>0.26, -5.4</sub> | 🟢 CT<br><sub>0.20, -18.3</sub> |
| **SpoofCeleb** | ⚪ CoT<br><sub>0.18, -5.7</sub> | 🟢 CT<br><sub>0.35, -2.8</sub> | — | 🟢 CT<br><sub>0.26, -13.7</sub> | 🟢 CT<br><sub>0.20, 7.2</sub> | 🟢 CT<br><sub>0.27, -4.8</sub> | 🟠 IO<br><sub>0.19, -24.0</sub> |
| **DiffSSD** | ⚪ CoT<br><sub>0.15, -13.2</sub> | 🟠 IO<br><sub>0.36, -21.5</sub> | 🔴 AM<br><sub>0.17, -35.4</sub> | — | 🔴 AM<br><sub>0.15, -23.9</sub> | 🟠 IO<br><sub>0.19, -24.7</sub> | 🔴 AM<br><sub>0.18, -28.1</sub> |
| **FakeOrReal** | ⚪ CoT<br><sub>0.13, -16.1</sub> | 🟠 IO<br><sub>0.24, -25.4</sub> | 🔴 AM<br><sub>0.15, -36.9</sub> | 🔴 AM<br><sub>0.17, -30.9</sub> | — | 🟠 IO<br><sub>0.23, -22.0</sub> | 🔴 AM<br><sub>0.09, -41.9</sub> |

</details>

Machine-readable versions:

| File | Content |
|---|---|
| [`results/pairwise_diagnostics.csv`](results/pairwise_diagnostics.csv) | All 180 labelled cross-corpus pairs: `backbone, source, target, dd_eer, ss_eer, direction_alignment, transfer_gap, regime` |
| [`results/eer_matrices/`](results/eer_matrices/) | Full 5 × 7 DD-EER and SS-EER matrices per backbone, in-domain included |
| [`results/backbone_summary.csv`](results/backbone_summary.csv) | Table 3 and the per-backbone regime thresholds |

### 4. Robustness analysis

Do the transfer regimes survive degraded target audio? We perturb the **target** audio and recompute SS-EER, direction alignment and transfer gap for every backbone, while the source side (the Fisher direction fitted on clean source embeddings) is left untouched. The perturbed pairs are re-classified with the per-backbone **clean** medians of alignment and transfer gap (section 2), so a pair can move between regimes. *Regime retention* is the share of cross-corpus pairs that keep their clean regime (Figs. 3–4 of the paper).

| Family | Perturbation | Strengths (weak → strong) |
|---|---|---|
| MP3, AAC, Opus compression | encode/decode at a fixed bitrate | 64, 32, 16 kbps |
| White, pink, brown noise | additive noise at a fixed SNR | 20, 10, 5 dB |
| Bandpass filtering | Butterworth filter, order 5 | 300–3400, 500–3000, 700–2800 Hz |

<p align="center"><img src="results/perturbations/figures/retention_backbone_plot.png" width="100%"></p>

*Regime retention versus perturbation strength, one panel per backbone.*

<p align="center"><img src="results/perturbations/figures/transition_matrices.png" width="100%"></p>

*Where the pairs go: row-normalised transition matrices (%) per perturbation family, all backbones pooled. Rows are the clean regime, columns the regime under perturbation, and the diagonal is retention. CT: clean transfer, CoT: coincidental transfer, IO: intrinsic overlap, AM: axis mismatch.*

Everything is in [`results/perturbations/`](results/perturbations/), produced by `./run_perturbations.sh` and `6__analyze_perturbations.py` (see [Pipeline](#pipeline)):

| Path | Content |
|---|---|
| `{model}/{ss_eer,direction_alignment,transfer_gap}_{tag}.csv` | Raw 5 × 7 (source × target) matrices of every condition; `tag` is `none` for clean audio, e.g. `white-noise_snr-db=10` otherwise |
| `perturbation_diagnostics.csv` | One row per backbone, condition and cross-corpus pair: the three quantities, their change with respect to clean, and the regime |
| `regime_summary.csv`, `regime_transitions.csv`, `regime_retention.csv` | Regime counts and retention per condition, transition counts per family and backbone, retention per strength |
| `figures/` | The two figures above, `transition_matrices_backbone.pdf` (the same with one row per backbone) and `rq1_diagnostic_quadrant_pert_{tag}.pdf` (clean → perturbed displacement of every pair in the alignment–gap plane, one per condition) |

---

## Reproducing the results

### Setup

```bash
pip install -r requirements.txt
cp config/example.yaml config/local.yaml   # then set the dataset roots
```

`config/local.yaml` provides the defaults of every script; any CLI flag overrides it. The example config holds the settings used in the paper.

### Pipeline

| Step | Script | Output |
|---|---|---|
| 1 | `python 1__train_models.py --model xlsr --train_dataset asvspoof5` | Linear probe on a frozen backbone, `checkpoints/{model}_{source}/`. Run for each backbone × source corpus (30 probes). |
| 2 | `python 2__analyze_space.py` | Statistical probe: SS-EER, direction alignment, transfer gap matrices, `outputs/{model}/` |
| 3 | `python 3__eval_models.py` | Data-driven probe: DD-EER of every trained probe on every target, `outputs/eval/` |
| 4 | `python 4__export_results.py [--markdown]` | Correlations, regimes, exports to `results/` (optionally prints the README tables) |
| 5 | `python 5__plot_figures.py` | Figs. 1–2 from `results/` |
| 6 | `./run_perturbations.sh` then `python 6__analyze_perturbations.py` | Robustness analysis: SS-EER, alignment and gap under perturbed targets (`results/perturbations/{model}/`), then regime transition matrices, regime retention and diagnostic maps per perturbation (`results/perturbations/`) |

Scripts 2 and 3 loop over all backbones (restrict with `--models`). Script 5 only needs the exported `results/`, so the figures can be reproduced without datasets or checkpoints.

Perturbed targets are obtained with script 2, e.g. `python 2__analyze_space.py --perturbation white-noise --perturbation_params snr-db=5`, which writes `{save_path}/{model}/*_white-noise_snr-db=5.csv` (the source corpora are always kept clean). Runs whose outputs exist are skipped unless `--overwrite` is given.

`run_perturbations.sh` runs the whole grid of `src/perturbation_grid.py` (clean baseline, MP3/AAC/Opus at 16–128 kbps, white/pink/brown noise at 5–20 dB SNR, three bandpass filters) for every backbone into `results/perturbations/`, e.g.

```bash
./run_perturbations.sh                                                    # everything that is missing
./run_perturbations.sh --overwrite                                        # recompute everything
./run_perturbations.sh --models xlsr w2v-base --perturbations colored-noise
python 6__analyze_perturbations.py [--no_diagnostic_maps]                 # tables and figures from those matrices
```

### Repository structure

```
├── 1__train_models.py          # data-driven probe: training
├── 2__analyze_space.py         # statistical (LDA) probe
├── 3__eval_models.py           # data-driven probe: evaluation
├── 4__export_results.py        # correlations, regimes, export to results/
├── 5__plot_figures.py          # paper figures
├── 6__analyze_perturbations.py # robustness analysis (tables and figures)
├── run_perturbations.sh        # runs script 2 over the perturbation grid
├── config/example.yaml
├── results/                    # full results of the paper
│   └── perturbations/          # robustness analysis: raw matrices per backbone, tables, figures
└── src/
    ├── analysis_utils.py       # SS-EER, direction alignment, transfer gap
    ├── data_utils.py           # corpus loaders, splits, dataset class
    ├── model_utils.py          # backbones, training/inference loops, embeddings
    ├── networks.py             # frozen SSL backbone + linear head
    ├── perturbations.py        # audio perturbations
    ├── perturbation_grid.py    # perturbation grid, output tags, figure labels
    ├── args.py
    └── utils.py
```

## Acknowledgements

This work was carried out through partnership and collaboration with the São Paulo Research Foundation (FAPESP) Horus project, Grant #2023/12865-8.

## AI disclosure

An AI assistant (Claude, by Anthropic) was used only to lay out this README and to clean up the code (removing unused code and unifying file naming). The research idea, methodology, implementation, experiments and results are exclusively the authors' own.
