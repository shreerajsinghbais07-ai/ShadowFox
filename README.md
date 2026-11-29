# Boston House Price Prediction

**ShadowFox Beginner Machine Learning Task**  
**Author:** Shreeraj Singh Bais

## Overview
A regression project using the Boston Housing CSV supplied for this task. It predicts the dataset's historical median-value target, `MEDV`.

> **Important:** `MEDV` is a historical median home value in thousands of US dollars, not today's market price. The classic Boston Housing dataset has known limitations. This is an educational exercise, not a real-world valuation, lending, or policy tool.

## Dataset
- Source: CSV supplied in this conversation for the ShadowFox task.
- Records used: 506
- Input features: 13
- Target: `MEDV`
- Split: 80% training / 20% testing (`random_state=42`).
- The uploaded CSV begins with a metadata row (`506, 13`); the project reads the following row as the column header and stores the normalized CSV in `data/`.

## Models and test results
Models are ranked by RMSE (lower is better).

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Gradient Boosting | 1.912 | 2.492 | 0.915 |
| Decision Tree | 2.308 | 2.925 | 0.883 |
| Random Forest | 2.120 | 3.159 | 0.864 |
| Linear Regression | 3.189 | 4.929 | 0.669 |

**Selected model:** Gradient Boosting

## Structure
- `data/` — normalized supplied dataset
- `notebooks/` — executed Jupyter notebook
- `results/` — saved charts and model comparison
- `models/` — saved best model
- `requirements.txt` — dependencies
- `.gitignore` — excludes virtual environments and generated Python files

## Run on Windows
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook notebooks/Boston_House_Price_Prediction.ipynb
```
Then choose **Kernel → Restart & Run All**.

## Technologies
Python, Pandas, NumPy, Matplotlib, Scikit-learn, Jupyter, Joblib.

## Reproducibility
The split and model random states are fixed. README scores were computed using the supplied CSV and the model configurations in the notebook. Results may change if the dataset or configuration changes.


# Car Selling Price Prediction

A Machine Learning project that predicts the **selling price of a used car** based on features like manufacture year, present price, kilometers driven, fuel type, transmission, and more.

Built as part of the **ShadowFox Machine Learning Internship** (Intermediate Level Task).

---

## Project Structure

```
Car_Selling_Price_Prediction/
│
├── data/
│   └── car.csv                      # Dataset (301 car listings)
│
├── notebooks/
│   ├── Car_Price_Analysis.ipynb     # Main analysis notebook
│   └── analysis_runner.py           # Script version (generates all artifacts)
│
├── models/
│   ├── best_model_pipeline.joblib   # Saved best ML pipeline (Linear Regression)
│   └── feature_meta.joblib          # Feature names and model metadata
│
├── results/
│   ├── 01_selling_price_distribution.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_present_vs_selling_price.png
│   ├── 04_price_by_fuel_type.png
│   ├── 05_price_by_transmission.png
│   ├── 06_year_vs_price.png
│   ├── 07_kms_driven_vs_price.png
│   ├── 08_seller_type_distribution.png
│   ├── 09_model_comparison_metrics.png
│   ├── 10_r2_comparison.png
│   ├── 11_actual_vs_predicted.png
│   ├── 12_residual_plots.png
│   ├── 13_feature_importances.png
│   └── model_metrics.csv            # Metrics for all three
├── screenshots/
│   └── app_prediction.png 
│
├── app.py                           # Streamlit web application
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

---

## Dataset

**File:** `data/car.csv`
**Source:** Used car sales dataset (original source not independently verified)
**Rows:** 301 (299 after removing 2 duplicates)
**Target:** `Selling_Price` (price values as recorded in the dataset; currency units should be confirmed from the original source)

| Column | Type | Description |
|---|---|---|
| Car_Name | str | Name of the car model |
| Year | int | Year of manufacture (2003 – 2018) |
| Selling_Price | float | **Target** — price the car was sold for (unit unverified) |
| Present_Price | float | Current ex-showroom price of the car (unit unverified) |
| Kms_Driven | int | Total kilometers driven |
| Fuel_Type | str | Petrol / Diesel / CNG |
| Seller_Type | str | Dealer / Individual |
| Transmission | str | Manual / Automatic |
| Owner | int | Number of previous owners (0, 1, 3) |

---

## Feature Engineering

No `Car_Age` column is computed. The dataset's collection/reference year is not documented,
so computing `Car_Age = reference_year - Year` would introduce an arbitrary numerical bias.
The raw `Year` column is used directly as a numeric feature — it encodes the same information
without any unverified assumption.

**`Car_Name`** is dropped — there are too many unique values (highly cardinal) without useful
grouping that generalises across the dataset.

**Features passed to the model:**

| Feature | Type | Notes |
|---|---|---|
| `Year` | numeric | Year of manufacture |
| `Present_Price` | numeric | Current ex-showroom price (unit unverified) |
| `Kms_Driven` | numeric | Total kilometers driven |
| `Owner` | numeric | Number of previous owners |
| `Fuel_Type` | categorical | One-hot encoded |
| `Seller_Type` | categorical | One-hot encoded |
| `Transmission` | categorical | One-hot encoded |

---

## Models Trained

All three models are trained on the same 80/20 split (`random_state=42`).
Preprocessing (StandardScaler + OneHotEncoder) is fitted only on training data.

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| **Linear Regression** ✓ | 1.4729 | 6.3708 | 2.5240 | **0.7528** |
| Decision Tree | 1.4147 | 10.2257 | 3.1978 | 0.6032 |
| Random Forest | 1.5640 | 14.5151 | 3.8099 | 0.4368 |

**Best Model: Linear Regression** (R² = 0.7528)

> Linear Regression achieved the best overall performance on the test set based on RMSE and R².
>
> - The dataset contains 299 records after duplicate removal.
> - `Present_Price` shows a strong relationship with `Selling_Price`.
> - The Decision Tree achieved a lower MAE, while Linear Regression achieved better RMSE and R².
> - Model performance may vary with different data splits and hyperparameter settings.

---

## Evaluation Metrics Explained

| Metric | What it measures |
|---|---|
| **MAE** (Mean Absolute Error) | Average absolute prediction error in the target's recorded units — lower is better |
| **MSE** (Mean Squared Error) | Average squared prediction error — lower is better |
| **RMSE** (Root Mean Squared Error) | Prediction error in the same scale as the target — lower is better |
| **R²** (R-squared) | Fraction of variance in Selling_Price explained by the model — closer to 1.0 is better |

---

## Key Findings

- `Present_Price` is the **strongest predictor** of selling price (highest correlation and feature importance).
- **Diesel cars** tend to fetch higher selling prices than Petrol cars.
- **Automatic transmission** cars generally sell at a premium.
- **Newer cars** (higher `Year`) command higher resale values.
- Most cars in the dataset are **first-owner** (Owner = 0), which tend to have higher resale values.

---

## Setup and Usage

### 1. Create and activate virtual environment (Python 3.12.10)

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS/Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the analysis

**Option A — Python script (generates all artifacts):**
```bash
python notebooks/analysis_runner.py
```

**Option B — Jupyter Notebook (interactive):**
```bash
jupyter lab
# Open notebooks/Car_Price_Analysis.ipynb
# The notebook auto-detects the project root whether Jupyter is launched from
# the project root or from the notebooks/ directory.
```

### 4. Launch the Streamlit app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. Enter car details and click **Predict Selling Price**.

---

## Technology Stack

- **Python 3.12.10**
- **Pandas** — data loading and manipulation
- **NumPy** — numerical operations
- **Matplotlib / Seaborn** — data visualizations
- **Scikit-learn** — ML models, preprocessing pipelines, evaluation metrics
- **Joblib** — model serialization
- **Streamlit** — interactive web application
- **JupyterLab** — interactive notebook environment

---

## Author

ShadowFox Machine Learning Internship  
Intermediate Level Project — Car Selling Price Prediction
