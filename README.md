# Calories Burn Prediction

Predicting calories burned during exercise with a hand-built **Encoder → Decoder** regression pipeline, a comparison of **four data-cleaning strategies**, and **five linear decoders**, reaching **R² = 0.992** on the full test set.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Farouk41/Calories_Project/blob/main/Calories_Project_Simple_Final_Update.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/status-complete-success)

---

## Overview

The dataset contains 15,000 workout records with deliberately **messy data** (missing values and physiologically impossible values). The project treats the problem as an *encoder–decoder* pipeline:

- **Encoder** `Z = f(X)`: turns raw features into model-ready representations (One-Hot + Standard Scaling, with an optional polynomial expansion).
- **Decoder** `ŷ = f(Z)`: maps `Z` to predicted calories using five different regression solvers.

## Dataset

`calories_Dataset.xlsx`: 15,000 rows × 9 columns.

| Column | Type | Notes |
|---|---|---|
| `User_ID` | Identifier | Dropped |
| `Gender` | Categorical | One-Hot encoded; 900 missing |
| `Age`, `Height`, `Weight`, `Duration`, `Heart_Rate`, `Body_Temp` | Numerical | Standard-scaled; contain missing/invalid values |
| `Calories` | **Target** | Calories burned |

## Methodology

1. **EDA**: histograms, gender distribution, boxplots, scatter plots, correlation heatmap.
2. **Train/Test split first** (80/20, `random_state=42`) so no statistic leaks from the test set.
3. **Validation rules**: values outside realistic ranges (e.g. `Heart_Rate` outside 60–150, `Duration` outside 1–30) become `NaN`.
4. **Four cleaning strategies**

   | Method | Description | Training rows kept |
   |---|---|---|
   | A | Drop rows + IQR outlier filter | 9,270 (77.2%) |
   | B | Drop rows by validation rules | 9,347 (77.9%) |
   | C | Fill with train **median** | 12,000 (100%) |
   | D | Fill with **KNN imputer** (k=5, on scaled data) | 12,000 (100%) |

5. **Two encoders**: *Method 1* One-Hot + Scaling (7 features) · *Method 2* adds degree-2 polynomial interactions (35 features).
6. **Five decoders**: Normal Equation · Gradient Descent (both from scratch) · Ridge · Lasso · Elastic Net (CV-tuned).
7. **Evaluation** on a *Clean Test* set (1,631 complete rows, a fair comparison across all methods) and an *All Test* set (3,000 rows including imputed ones, closer to reality).
8. **Feature selection**, **model export** (`pickle`) and a simple **monitoring** check.

## Results

R² on the **All Test** set (3,000 rows), cleaning method **D (KNN)**:

| Decoder | Method 1 (Classical) | Method 2 (Polynomial) |
|---|---|---|
| Normal Equation | 0.9631 | **0.9922** |
| Gradient Descent | 0.9631 | **0.9922** |
| Ridge | 0.9631 | **0.9922** |
| Lasso | 0.9630 | 0.9921 |
| Elastic Net | 0.9614 | 0.9914 |

On the Clean Test set the same model reaches **R² = 0.9976**.

**Key findings**

- **Polynomial interactions matter far more than the choice of decoder.** All five decoders land within 0.002 R² of each other, while adding interactions lifts R² from ~0.963 to ~0.992.
- Gradient Descent converges to the Normal Equation solution (max coefficient difference ≈ 6×10⁻⁶).
- `Duration` is by far the strongest predictor, followed by `Heart_Rate`, `Body_Temp` (negative) and `Age`.
- Lasso zeroes out 13 of 35 polynomial coefficients, acting as automatic feature selection.
- Dropping `Height` and `Gender` costs little: with Method 2 on the Clean Test set R² goes from 0.9976 to 0.9945.

## Final Model & Usage

Final pipeline: **KNN imputation + polynomial encoder + Ridge**, saved to `calories_model.pkl` by the notebook.

```python
example = {"Gender": "male", "Age": 30, "Height": 175, "Weight": 70,
           "Duration": 20, "Heart_Rate": 110, "Body_Temp": 40.0}
predict_calories(example)   # ≈ 130 kcal
```

## Repository Structure

```
Calories_Project/
├── Calories_Project_Simple_Final_Update.ipynb   # Full solution
├── calories_Dataset.xlsx                        # Dataset
└── README.md
```

## Run It

```bash
git clone https://github.com/Farouk41/Calories_Project.git
cd Calories_Project
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl jupyter
jupyter notebook Calories_Project_Simple_Final_Update.ipynb
```

Or click the **Open In Colab** badge above.

## Tech Stack

Python · Pandas · NumPy · Matplotlib · Seaborn · scikit-learn

## Author

**Abdulrahman Farouk**, Machine Learning Engineer Trainee (DEPI · Microsoft ML track)
[LinkedIn](https://www.linkedin.com/in/abdulrahman-farouk-9b679a367/) · [Portfolio](https://my-portfolio-nine-blond-28.vercel.app/) · [GitHub](https://github.com/Farouk41)
