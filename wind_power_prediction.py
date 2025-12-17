import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 80)
print("WIND POWER GENERATION PREDICTION USING REGRESSION MODELS")
print("=" * 80)

# Download the dataset
print("\n[1/7] Downloading dataset from Kaggle...")
try:
    path = kagglehub.dataset_download("mubashirrahim/wind-power-generation-data-forecasting")
    print(f"✓ Dataset downloaded successfully!")
    print(f"Path to dataset files: {path}")
except Exception as e:
    print(f"✗ Error downloading dataset: {e}")
    exit(1)

# Load the data
print("\n[2/7] Loading and exploring data...")
import os
csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
print(f"Found CSV files: {csv_files}")

# Load the first CSV file (adjust if needed)
data_file = os.path.join(path, csv_files[0])
df = pd.read_csv(data_file)

print(f"\n✓ Data loaded successfully!")
print(f"Dataset shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())
print(f"\nDataset info:")
print(df.info())
print(f"\nStatistical summary:")
print(df.describe())
print(f"\nMissing values:")
print(df.isnull().sum())

# Data preprocessing
print("\n[3/7] Preprocessing data...")

# Handle missing values if any
if df.isnull().sum().sum() > 0:
    print("Handling missing values...")
    df = df.dropna()
    print(f"✓ Missing values removed. New shape: {df.shape}")

# Identify target variable (likely 'Power' or similar)
potential_targets = ['Power', 'power', 'ActivePower', 'active_power', 'LV ActivePower (kW)']
target_col = None
for col in potential_targets:
    if col in df.columns:
        target_col = col
        break

# If not found, use the last column or ask user to specify
if target_col is None:
    print("\nAvailable columns:")
    for i, col in enumerate(df.columns):
        print(f"{i+1}. {col}")
    target_col = df.columns[-1]  # Default to last column
    print(f"\n⚠ Using '{target_col}' as target variable (last column)")
else:
    print(f"✓ Target variable identified: '{target_col}'")

# Separate features and target
X = df.drop(columns=[target_col])
y = df[target_col]

# Handle datetime/time columns first (before categorical)
time_cols = X.select_dtypes(include=['object']).columns
for col in time_cols:
    # Try to convert to datetime
    try:
        X[col] = pd.to_datetime(X[col])
        print(f"Processing datetime column: {col}")
        X[f'{col}_year'] = X[col].dt.year
        X[f'{col}_month'] = X[col].dt.month
        X[f'{col}_day'] = X[col].dt.day
        X[f'{col}_hour'] = X[col].dt.hour
        X[f'{col}_dayofweek'] = X[col].dt.dayofweek
        X = X.drop(columns=[col])
    except:
        pass  # Keep as categorical if conversion fails

# Handle remaining categorical variables if any
categorical_cols = X.select_dtypes(include=['object']).columns
if len(categorical_cols) > 0:
    print(f"Converting categorical columns: {list(categorical_cols)}")
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

print(f"✓ Features shape: {X.shape}")
print(f"✓ Target shape: {y.shape}")

# Split the data
print("\n[4/7] Splitting data into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"✓ Training set: {X_train.shape[0]} samples")
print(f"✓ Test set: {X_test.shape[0]} samples")

# Feature scaling
print("\n[5/7] Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✓ Features scaled successfully!")

# Initialize models
print("\n[6/7] Training regression models...")
models = {
    'Multiple Linear Regression': LinearRegression(),
    'Support Vector Regression': SVR(kernel='rbf', C=10, gamma='scale', epsilon=0.1, cache_size=1000),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=15, n_jobs=-1),
    'Artificial Neural Network': MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42, 
                                               early_stopping=True, validation_fraction=0.1)
}

# For SVR, use a subset of data to speed up training
use_subset_for_svr = True
subset_size = 5000  # Use 5000 samples instead of 35040

# Train and evaluate models
results = {}
predictions = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # For SVR, use subset of data to speed up training
    if name == 'Support Vector Regression' and use_subset_for_svr:
        print(f"  Using {subset_size} samples for faster training (SVR is computationally expensive)")
        indices = np.random.choice(X_train_scaled.shape[0], subset_size, replace=False)
        X_train_subset = X_train_scaled[indices]
        y_train_subset = y_train.iloc[indices]
        model.fit(X_train_subset, y_train_subset)
    else:
        model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2 Score': r2
    }
    predictions[name] = y_pred
    
    print(f"✓ {name} trained successfully!")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  R² Score: {r2:.4f}")

# Display results
print("\n[7/7] Model Comparison:")
print("=" * 80)
results_df = pd.DataFrame(results).T
results_df = results_df.sort_values('R2 Score', ascending=False)
print(results_df)

# Find best model
best_model_name = results_df.index[0]
print(f"\n🏆 Best Model: {best_model_name}")
print(f"   R² Score: {results_df.loc[best_model_name, 'R2 Score']:.4f}")
print(f"   RMSE: {results_df.loc[best_model_name, 'RMSE']:.4f}")

# Visualizations
print("\n[Visualization] Creating plots...")

# Create output directory in project folder
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
os.makedirs(output_dir, exist_ok=True)
print(f"Saving visualizations to: {output_dir}")

# 1. Model Comparison - R² Scores
plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
colors = plt.cm.viridis(np.linspace(0, 1, len(results_df)))
plt.barh(results_df.index, results_df['R2 Score'], color=colors)
plt.xlabel('R² Score', fontsize=12)
plt.title('Model Comparison - R² Score', fontsize=14, fontweight='bold')
plt.xlim(0, 1)
for i, v in enumerate(results_df['R2 Score']):
    plt.text(v + 0.01, i, f'{v:.4f}', va='center')

# 2. Model Comparison - RMSE
plt.subplot(1, 2, 2)
plt.barh(results_df.index, results_df['RMSE'], color=colors)
plt.xlabel('RMSE', fontsize=12)
plt.title('Model Comparison - RMSE', fontsize=14, fontweight='bold')
for i, v in enumerate(results_df['RMSE']):
    plt.text(v + max(results_df['RMSE'])*0.01, i, f'{v:.2f}', va='center')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'model_comparison.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: model_comparison.png")

# 3. Actual vs Predicted for ALL models - Individual Comparison
fig, axes = plt.subplots(2, 2, figsize=(16, 14))
axes = axes.flatten()

model_names = list(predictions.keys())
colors_scatter = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

for idx, (name, color) in enumerate(zip(model_names, colors_scatter)):
    ax = axes[idx]
    y_pred = predictions[name]
    
    # Scatter plot
    ax.scatter(y_test, y_pred, alpha=0.4, s=15, c=color, edgecolors='none')
    
    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2.5, label='Perfect Prediction')
    
    # Metrics
    r2 = results[name]['R2 Score']
    rmse = results[name]['RMSE']
    mae = results[name]['MAE']
    
    ax.set_xlabel('Actual Power', fontsize=11, fontweight='bold')
    ax.set_ylabel('Predicted Power', fontsize=11, fontweight='bold')
    ax.set_title(f'{name}\nR²={r2:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}', 
                 fontsize=12, fontweight='bold', pad=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper left', fontsize=9)
    ax.set_aspect('equal', adjustable='box')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'all_models_comparison.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: all_models_comparison.png")

# 4. Best model detailed analysis
plt.figure(figsize=(14, 6))
best_predictions = predictions[best_model_name]

plt.subplot(1, 2, 1)
plt.scatter(y_test, best_predictions, alpha=0.5, s=20, c='#2ca02c')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Power', fontsize=12)
plt.ylabel('Predicted Power', fontsize=12)
plt.title(f'{best_model_name} - Actual vs Predicted', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

# 5. Residuals plot
plt.subplot(1, 2, 2)
residuals = y_test - best_predictions
plt.scatter(best_predictions, residuals, alpha=0.5, s=20, c='#2ca02c')
plt.axhline(y=0, color='r', linestyle='--', lw=2)
plt.xlabel('Predicted Power', fontsize=12)
plt.ylabel('Residuals', fontsize=12)
plt.title(f'{best_model_name} - Residual Plot', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'best_model_analysis.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: best_model_analysis.png")

# 6. Feature Importance for best model (if applicable)
if best_model_name in ['Random Forest']:
    plt.figure(figsize=(12, 8))
    best_model = models[best_model_name]
    
    # Get feature importance from the model trained on original features
    # We need to retrain on original features for interpretability
    temp_model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=15, n_jobs=-1)
    temp_model.fit(X_train, y_train)
    
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': temp_model.feature_importances_
    }).sort_values('Importance', ascending=False).head(15)
    
    plt.barh(feature_importance['Feature'], feature_importance['Importance'])
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.title(f'{best_model_name} - Top 15 Feature Importance', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved: feature_importance.png")
    
    print(f"\nTop 10 Most Important Features:")
    print(feature_importance.head(10).to_string(index=False))

# Save results to CSV
results_df.to_csv(os.path.join(output_dir, 'model_results.csv'))
print(f"\n✓ Saved: model_results.csv")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE!")
print("=" * 80)
print(f"\nAll outputs saved to: {output_dir}")
