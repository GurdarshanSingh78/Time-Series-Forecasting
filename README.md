<div align="center">

# 🧠 Time-Series Forecasting Pipeline

<img src="https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/Notebook-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white"/>
<img src="https://img.shields.io/badge/Language-Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Model-Custom%20GRU-blueviolet?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge"/>

<br/>

> **Built from scratch.** No shortcuts. No `nn.GRU`. Pure gate logic, pure PyTorch.

<br/>

**Author:** Gurdarshan Singh &nbsp;|&nbsp; **Roll Number:** `102303217`

</div>

---

## 📌 Overview

This repository presents a complete **time-series forecasting pipeline** implemented from the ground up using PyTorch. The project benchmarks a hand-crafted recurrent architecture against classical and modern neural baselines — evaluated on two real-world datasets spanning energy production and financial markets.

All model hyperparameters are **deterministically derived from roll number `102303217`**, ensuring a fully unique, reproducible implementation.

---

## 📊 Datasets

| Dataset | Domain | Type | Source |
|---|---|---|---|
| 🔌 **Electricity Production** | Energy | Univariate Time-Series | Kaggle |
| 📈 **Apple Stock Prices (AAPL)** | Finance | Univariate Time-Series | Yahoo Finance |

---

## 🔢 Roll-Number Derived Parameters

Parameters were computed directly from roll number `102303217` to enforce uniqueness:

| Parameter | Value | Derivation |
|---|---|---|
| 🪟 **Window Size** | `17` | Sum of digits → `19 % 10 + 8` |
| 🔭 **Prediction Horizon** | `3` | Last 2 digits → `17 % 3 + 1` |
| 🧮 **Hidden Size** | `14` | First 3 digits → `102 % 16 + 8` |
| 🏗️ **Model Type** | `Custom GRU` | Last digit `7` is **ODD** |

---

## 🏛️ Architecture Overview

```
Input Window (t-16 → t)
        │
        ▼
┌───────────────────┐      ┌──────────────────┐
│   Custom GRU      │      │   MLP Baseline   │
│  (From Scratch)   │      │  (Feed-Forward)  │
│                   │      │                  │
│  Reset Gate  →  r │      │  Flatten Input   │
│  Update Gate → z  │      │  Linear + ReLU   │
│  New Gate    → n  │      │  Linear + ReLU   │
│  h_t = (1-z)·h +  │      │  Output Layer    │
│         z · ñ     │      │                  │
└───────────────────┘      └──────────────────┘
        │                          │
        └──────────┬───────────────┘
                   ▼
         Prediction Horizon = 3
              (t+1, t+2, t+3)
```

---

## 🤖 Models Implemented

### 🔷 Custom GRU *(Primary Model)*
> Built **entirely** using `nn.Linear` layers — no `nn.GRU`, no black boxes.

- Manually implemented **Update Gate** (`z`) and **Reset Gate** (`r`)
- Sequential hidden state propagation over the full window
- Full control over gradient flow and gating behaviour

### 🔶 MLP Baseline
> A feed-forward sanity check against sequential memory.

- Flattens the entire input window into a single vector
- Processes temporal data without any recurrence
- Useful for understanding how much sequential context matters

### 🔬 Comparison Models *(Evaluation Only)*
| Model | Library | Purpose |
|---|---|---|
| `nn.LSTM` | PyTorch Built-in | Gating mechanism comparison |
| `nn.Transformer` | PyTorch Built-in | Attention vs. recurrence comparison |

---

## 📁 Repository Structure

```
📦 time-series-forecasting/
 ┣ 📓 notebook.ipynb        ← Full pipeline: data → model → evaluation
 ┗ 📄 README.md
```

### What's inside `notebook.ipynb`:

- ✅ Data loading and preprocessing
- ✅ Sliding window construction (`window=17`, `horizon=3`)
- ✅ Custom GRU implementation (gates from scratch)
- ✅ MLP baseline
- ✅ Training loop with loss curves
- ✅ Evaluation: **MSE · MAE · RMSE**
- ✅ Visualizations: *Training Loss* & *Predictions vs. Actuals*
- ✅ Ablation study across window sizes

---

## 🔬 Ablation Study

The Custom GRU was evaluated across **three window sizes** to assess the impact of historical context on forecast quality:

| Window Size | Historical Context | Expected Behaviour |
|---|---|---|
| `8` | Short | May miss seasonal patterns |
| `17` ✅ | Medium *(roll-number default)* | Balanced performance |
| `34` | Long | Richer context, risk of overfitting |

> Metrics (MSE, MAE, RMSE) are compared across all configurations to identify the optimal lookback length.

---

## 📈 Evaluation Metrics

| Metric | Formula | Intuition |
|---|---|---|
| **MSE** | `mean((ŷ - y)²)` | Penalises large errors heavily |
| **MAE** | `mean(|ŷ - y|)` | Robust average deviation |
| **RMSE** | `√MSE` | Error in original units |

---

## ⚙️ Setup & Usage

```bash
# Clone the repository
git clone https://github.com/<your-username>/time-series-forecasting.git

# Open the notebook
jupyter notebook notebook.ipynb
# or upload directly to Google Colab
```

**Requirements:** `torch`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`

---

## 🧾 Academic Integrity

All model weights, gate computations, and window parameters are derived uniquely from roll number `102303217`. The Custom GRU implementation uses **zero** high-level recurrence APIs — every gate is written explicitly as a linear transformation followed by an activation function.

---

<div align="center">

*Built with 🔥 PyTorch &nbsp;·&nbsp; Roll No. 102303217 &nbsp;·&nbsp; Gurdarshan Singh*

</div>