# CodeAlpha Task 3: Car Price Prediction with Machine Learning

Predict the resale price of used cars (in **lakhs INR**) using features such as showroom price (`Present_Price`), engineered `Car_Age`, kilometers driven, fuel type, seller type, transmission, and owner history.

## Dataset
- `car_data.csv` — 301 rows cleaned to **299 unique records** (2 duplicates removed), years **2003–2018** (`Car_Age` computed relative to 2019).
- Source: public GitHub mirror of the Kaggle dataset linked in the CodeAlpha instructions (https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars).

## Model Results (80/20 Split + Shuffled 5-Fold CV)

| Model | MAE (lakhs) | RMSE (lakhs) | Test R² | 5-Fold CV R² |
|---|---:|---:|---:|---:|
| Linear Regression | 1.473 | 2.524 | 0.7528 | 0.8520 |
| Decision Tree | 1.139 | 2.315 | **0.7920** | 0.8904 |
| Random Forest | 1.454 | 3.471 | 0.5325 | 0.8494 |
| Gradient Boosting | 1.144 | 2.477 | 0.7620 | **0.8978** |

## Key Insights
- **Most important features (Random Forest):** `Present_Price` (**90.6%**), `Car_Age` (**7.1%**), `Kms_Driven` (**1.3%**).
- **Why cross-validation matters:** On the single 80/20 split, Random Forest dipped (`R² = 0.5325`) because a luxury **2017 Fortuner (`₹33.0L`)** outlier landed in the test set. Using **shuffled 5-fold CV** (important because the CSV groups cars and bikes together), **Gradient Boosting** achieves the best overall score (**R² = 0.8978**).
- **Sample prediction:** A 4-year-old Petrol Manual Dealer car (`Present_Price = ₹8.5L`, `30,000 km`) is predicted at **`₹6.41 lakhs`**.

## Visualizations

![Correlation Matrix](outputs/correlation_matrix.png)
![Actual vs Predicted](outputs/actual_vs_predicted.png)
![Feature Importance](outputs/feature_importance.png)

## How to Run

```bash
pip install -r requirements.txt
python3 car_price_prediction.py
```
