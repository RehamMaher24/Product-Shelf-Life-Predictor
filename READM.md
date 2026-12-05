# Product Shelf Life Prediction

A machine learning project that predicts the **shelf life of a product in days** from its type, packaging, additives, storage temperature and humidity.

## Live demo

**Try the predictor here (no code or login needed):**
https://rehammaher-shelf-life-predictor.hf.space

How to use it:
1. Choose the product type, package type and additives from the dropdowns.
2. Set the storage temperature and humidity with the sliders.
3. Click **Submit** to see the estimated shelf life in days.

The first visit after a long period of inactivity can take about a minute while the app wakes up.

## Project contents

| File | Description |
|---|---|
| `proudcts__1_.csv` | Original dataset (500 products, 6 columns) |
| `01_data_cleaning.ipynb` | Cleans the raw data and saves `products_clean.csv` |
| `02_eda_report.ipynb` | Exploratory data analysis, builds `eda_report.html` |
| `03_model_training.ipynb` | Trains and compares the models, saves them, and creates the web app files |
| `products_clean.csv` | Cleaned dataset |
| `eda_report.html` | Standalone EDA report (open it in any browser) |
| `model_comparison.csv` | Test scores of all models |
| `best_model.pkl` | The selected model, used by the web app |
| `models/` | Every trained model saved as `.pkl` (and the PyTorch model as `.pt`) |
| `hf_space/` | The 4 files the web app runs on: `app.py`, `best_model.pkl`, `requirements.txt`, `README.md` |

## Dataset

| Column | Type | Description |
|---|---|---|
| `product_type` | category | Bakery, Dairy, Meat, Produce, Snacks |
| `package_type` | category | Carton, Glass, Paper, Plastic |
| `additives` | category | Preservative_A, Preservative_B, or No_additive |
| `storage_temperature` | number | Storage temperature (range in the data: 0 to 10) |
| `humidity` | number | Storage humidity (range in the data: 30 to 90) |
| `shelf_life_days` | number | **Target**: shelf life in days (range: 14 to 34) |

## What was done

**1. Data cleaning**
- No duplicate rows and no outliers were found.
- About a third of the `additives` values were blank. Products with a blank value have a clearly shorter shelf life, so the blank means "no additive" and was labelled `No_additive` instead of being filled with the most common value.

**2. Exploratory analysis** (full details in `eda_report.html`)
- Higher storage temperature goes with shorter shelf life (correlation about -0.35).
- Higher humidity goes with longer shelf life (correlation about 0.43).
- Dairy has the shortest average shelf life and Snacks the longest.
- Products with a preservative last about 4 days longer on average than products with no additive.
- Package type makes almost no difference.

**3. Modeling**
- 80% of the data was used for training and 20% for testing.
- Preprocessing (one-hot encoding and scaling) is part of the saved model, so it accepts raw values.
- The models were compared on R², MAE, RMSE and the share of predictions within 2 days of the real value.
- The best model was chosen using cross-validation on the training data, so the test set stayed untouched.

## Results (test set, 100 products)

| Model | R² | MAE (days) | Predictions within 2 days |
|---|---|---|---|
| Ridge | 0.926 | 0.78 | 94% |
| Linear Regression | 0.925 | 0.78 | 94% |
| Gradient Boosting | 0.914 | 0.87 | 93% |
| XGBoost | 0.911 | 0.87 | 93% |
| Random Forest | 0.909 | 0.86 | 91% |

The selected model is **Linear Regression**. On average its prediction is off by less than one day. The simpler models performed best because the relationship between the inputs and shelf life is close to linear in this dataset.

See `model_comparison.csv` for the complete table, including the PyTorch neural network.

## How to reproduce

1. Open Google Colab and upload `proudcts__1_.csv`.
2. Run `01_data_cleaning.ipynb`, then `02_eda_report.ipynb`, then `03_model_training.ipynb` (*Runtime > Run all* in each).
3. To deploy the app, create a free Hugging Face Space (Gradio, CPU) and upload the 4 files from the `hf_space/` folder created by notebook 3.

## Notes and limits

- The model is trained on 500 products, with temperature between 0 and 10 and humidity between 30 and 90. Predictions outside these ranges are not reliable, which is why the app's sliders are limited to them.
- The five product types, four package types and three additive options in the dropdowns are the only ones the model knows.
- The patterns above show association in the data, not proof that one factor causes another.

## Tools

Python, pandas, scikit-learn, XGBoost, PyTorch, matplotlib, seaborn, Gradio, Hugging Face Spaces.