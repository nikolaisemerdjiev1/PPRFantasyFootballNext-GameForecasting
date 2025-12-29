# PPR Fantasy Football Next-Game Forecasting 

This repository contains **the code of my model** of a fantasy football project: a deep learning model that predicts an NFL player’s **next-game PPR fantasy points** from a rolling **6-game history** of per-game features.

**Important note about collaboration**
- The **written report** in this repo was created **collaboratively with two other team members**.
- **This repo only includes my PPR next-game forecasting code (Model 1)** and supporting assets needed to run it.

---

## What’s in this repo

- `Model_1.ipynb` — my end-to-end notebook (data prep → training → evaluation → plots)
- `ProjectReport.pdf` — team report (collaborative)

---

## Approach (Model 1)

- Builds fixed-length sequences from each player’s **last 6 games**
- Uses **numeric per-game stats** (the notebook automatically selects numeric columns and scales them)
- Adds **team + position embeddings** to provide categorical context
- Trains a **GRU-based sequence model** with a dense prediction head and **early stopping**
- Compares performance to simple baselines (mean, persistence, EWMA, linear regression)

---

## Results (high level)

On a held-out **2023–2024** test split, the GRU sequence model achieved:

- **MAE:** 4.85 PPR points  
- **RMSE:** 6.48 PPR points  

For context, league-wide weekly PPR points have a standard deviation of a little over **8** points, so the model’s typical error is meaningfully smaller than week-to-week variance.

---

## Requirements

- Python 3.10+ recommended
- Common packages used in the notebook:
  - `numpy`, `pandas`, `matplotlib`
  - `scikit-learn`
  - `tensorflow` (Keras)

Install (example):

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow
```

---

## Data

The dataset is included in this repository:

- `weekly_player_stats_all.csv`

The notebook relies on columns like:
- `season`, `week`
- `recent_team`, `position`
- `fantasy_points_ppr` (target)

All other numeric columns are treated as candidate features.


---

## Running the notebook

Option 1: Jupyter
```bash
jupyter notebook Model_1.ipynb
```

Option 2: VS Code
- Open the repo folder in VS Code
- Open `Model_1.ipynb`
- Select a Python interpreter with the required packages

---

## Acknowledgments

- Team report authored collaboratively with two teammates (included for course submission context).
- Model 1 notebook/code in this repository is my individual implementation of the **PPR next-game forecasting** approach.

