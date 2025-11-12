import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
import onnx
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import os
import warnings

# Suppress sklearn RuntimeWarnings (divide by zero, overflow, invalid value)
warnings.filterwarnings('ignore', category=RuntimeWarning, module='sklearn')

DATA_PATH = "data/raw/cs-training.csv"
OUTPUT_DIR = "output/models"
MODEL_NAME = "simple_lr_model.onnx"
RANDOM_STATE = 123

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading data...")
df = pd.read_csv(DATA_PATH)

print("Selecting features...")
# Original feature names from the dataset
original_features = ['age', 'MonthlyIncome', 'NumberOfTime30-59DaysPastDueNotWorse']
# Convert to snake_case and shorten long feature names
feature_mapping = {
    'age': 'age',
    'MonthlyIncome': 'monthly_income',
    'NumberOfTime30-59DaysPastDueNotWorse': 'days_past_due_30_59'
}
target = 'SeriousDlqin2yrs'

X = df[original_features].copy()
# Rename columns to snake_case
X = X.rename(columns=feature_mapping)
y = df[target].copy()

print(f"Data shape: {X.shape}")
print(f"Target distribution: {y.value_counts().to_dict()}")

print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

print("Creating preprocessing pipeline...")
preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

print("Fitting preprocessor...")
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("Training logistic regression model...")
model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
model.fit(X_train_processed, y_train)

print("Evaluating model...")
y_pred_proba = model.predict_proba(X_test_processed)[:, 1]
y_pred = model.predict(X_test_processed)

roc_auc = roc_auc_score(y_test, y_pred_proba)
accuracy = accuracy_score(y_test, y_pred)

print(f"ROC AUC: {roc_auc:.4f}")
print(f"Accuracy: {accuracy:.4f}")

print("Creating full pipeline for ONNX conversion...")
full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', model)
])

print("Converting to ONNX...")
# Create separate inputs for each feature (one per feature with shape [None, 1])
initial_type = []
for col in X.columns:
    initial_type.append((col, FloatTensorType([None, 1])))

onnx_model = convert_sklearn(
    full_pipeline,
    initial_types=initial_type,
    target_opset=12,
    options={"zipmap": False}
)

# Set IR version to 9 for compatibility with older ONNX Runtime versions
onnx_model.ir_version = 9

# Add model description and metadata
from onnx import StringStringEntryProto
feature_list = ", ".join(X.columns.tolist())
feature_names_str = ",".join(X.columns.tolist())

onnx_model.doc_string = f"Logistic regression model predicting {target} using features: {feature_list}"

# Add metadata properties
for key, value in [("feature_names", feature_names_str), ("target_name", target)]:
    meta = StringStringEntryProto()
    meta.key = key
    meta.value = value
    onnx_model.metadata_props.append(meta)

# Add input descriptions
for input_tensor, col_name in zip(onnx_model.graph.input, X.columns):
    input_tensor.doc_string = f"Feature: {col_name}"

print(f"Saving ONNX model to {OUTPUT_DIR}/{MODEL_NAME}...")
onnx_path = os.path.join(OUTPUT_DIR, MODEL_NAME)
with open(onnx_path, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"Model saved successfully to {onnx_path}")