# Wind Power Generation Prediction Project

## Overview
This project implements multiple regression models to predict wind power generation using meteorological data from Kaggle.

## Dataset
- **Source**: Kaggle - Wind Power Generation Data Forecasting
- **Dataset ID**: `mubashirrahim/wind-power-generation-data-forecasting`
- **Size**: 43,800 samples
- **Features**: 9 input features + 1 target variable (Power)

### Features
1. **Time** - Timestamp (converted to year, month, day, hour, dayofweek)
2. **temperature_2m** - Temperature at 2 meters height
3. **relativehumidity_2m** - Relative humidity at 2 meters
4. **dewpoint_2m** - Dew point temperature
5. **windspeed_10m** - Wind speed at 10 meters height
6. **windspeed_100m** - Wind speed at 100 meters height
7. **winddirection_10m** - Wind direction at 10 meters
8. **winddirection_100m** - Wind direction at 100 meters
9. **windgusts_10m** - Wind gusts at 10 meters
10. **Power** - Target variable (wind power generation)

## Models Implemented

### 1. Linear Regression
- **RMSE**: 0.1764
- **MAE**: 0.1392
- **R² Score**: 0.6239

### 2. Ridge Regression
- **RMSE**: 0.1764
- **MAE**: 0.1392
- **R² Score**: 0.6239

### 3. Lasso Regression
- **RMSE**: 0.2877
- **MAE**: 0.2516
- **R² Score**: -0.0001 (poor performance)

### 4. Decision Tree Regressor
- **RMSE**: 0.1643
- **MAE**: 0.1213
- **R² Score**: 0.6739

### 5. **Random Forest Regressor** ⭐ (Best Model)
- **RMSE**: 0.1377
- **MAE**: 0.1018
- **R² Score**: 0.7708
- **Configuration**: 100 estimators, max_depth=15

### 6. Gradient Boosting Regressor
- **RMSE**: 0.1454
- **MAE**: 0.1098
- **R² Score**: 0.7446

## Key Results

### Best Model: Random Forest
The Random Forest Regressor achieved the best performance with:
- **77.08% of variance explained** (R² = 0.7708)
- **Lowest prediction error** (RMSE = 0.1377)
- **Most accurate predictions** (MAE = 0.1018)

### Top 10 Most Important Features
1. **windspeed_100m** (73.48%) - Dominant predictor
2. **dewpoint_2m** (2.97%)
3. **temperature_2m** (2.86%)
4. **Time_day** (2.62%)
5. **windgusts_10m** (2.61%)
6. **Time_hour** (2.55%)
7. **winddirection_100m** (2.25%)
8. **relativehumidity_2m** (2.24%)
9. **winddirection_10m** (2.21%)
10. **windspeed_10m** (1.93%)

## Key Insights
1. **Wind speed at 100m** is by far the most important predictor (73.48% importance), which makes physical sense as higher altitude wind speeds directly impact turbine power generation.

2. **Ensemble methods** (Random Forest and Gradient Boosting) significantly outperformed linear models, suggesting non-linear relationships in the data.

3. **Time-based features** (hour, day) contribute meaningfully to predictions, capturing daily and seasonal patterns in wind power generation.

4. **Temperature and humidity** play supporting roles through their effects on air density and wind patterns.

## Data Preprocessing
- Converted timestamp to temporal features (year, month, day, hour, dayofweek)
- Standardized features using StandardScaler for linear models
- Train-test split: 80% training (35,040 samples), 20% testing (8,760 samples)
- No missing values in the dataset

## Visualizations Generated
1. **model_comparison.png** - Bar charts comparing all models by R² Score and RMSE
2. **best_model_analysis.png** - Actual vs Predicted scatter plot and Residuals plot for Random Forest
3. **feature_importance.png** - Feature importance ranking for Random Forest
4. **model_results.csv** - Detailed metrics for all models

## Files in Project
- `wind_power_prediction.py` - Main script with complete implementation
- `model_results.csv` - Numerical results comparison
- `*.png` - Visualization outputs

## How to Run
```bash
# Activate virtual environment
.venv\Scripts\activate

# Run the prediction script
python wind_power_prediction.py
```

## Requirements
- Python 3.13+
- kagglehub
- pandas
- scikit-learn
- numpy
- matplotlib
- seaborn

## Future Improvements
1. Hyperparameter tuning using GridSearchCV or RandomizedSearchCV
2. Feature engineering (wind speed ratios, interaction terms)
3. Cross-validation for more robust performance estimates
4. Neural network models for complex pattern recognition
5. Time series analysis considering temporal dependencies
6. Ensemble stacking combining multiple models

## Author
Created on December 17, 2025
