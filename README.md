# Ford Used-Car Price Predictor

An end-to-end Streamlit dashboard based on the supplied notebook. It predicts Ford used-car prices with Linear Regression and compares the notebook’s two encoding strategies:

- One-hot encoding for `model`, `transmission`, and `fuelType`
- Label-style ordinal encoding for the same categorical columns

The one-hot model is used by the interactive prediction form because it preserves the independent nature of categories. On the supplied dataset and the notebook-aligned 67/33 split, it should produce an R² close to 0.84. The source dataset contains UK prices in GBP; the dashboard converts displayed prices and errors to INR using an editable GBP-to-INR rate.

## Project structure

```text
ford-car-price-dashboard/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── notebook_ford_car_price_prediction.ipynb
├── data/
│   └── ford.csv
├── src/
│   └── model_utils.py
└── .streamlit/
    └── config.toml
```

## Run locally

### Windows PowerShell

```powershell
cd ford-car-price-dashboard
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### macOS/Linux

```bash
cd ford-car-price-dashboard
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The browser will open the dashboard at the local Streamlit address shown in the terminal.
If it does not open automatically, copy the **Local URL** (usually `http://localhost:8501`) into Chrome. Keep the terminal window open while using the dashboard.

On Windows, you can also double-click `run_app.bat`; it creates the virtual environment, installs the requirements, and starts the dashboard.

## Reproduce the notebook metrics

```bash
python train_model.py
```

The app also lets you upload a replacement CSV. It must contain these columns:

```text
model, year, price, transmission, mileage, fuelType, tax, mpg, engineSize
```

## Dashboard sections

1. **Predict price** – enter car details and receive an estimated selling price.
2. **Model evaluation** – compare R², adjusted R², MAE, RMSE, and actual-vs-predicted values.
3. **Explore the data** – inspect price distribution, correlations, mileage, and model-level prices.
4. **Dataset** – view a preview, descriptive statistics, and download the cleaned data.

## Notes

The displayed ±10% price range is a simple indicative band for the interface; it is not a statistical confidence interval. The dataset contains UK-style prices and Ford vehicle attributes, so predictions should be interpreted as estimates for similar data.

