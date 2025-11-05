import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score

# Load sample data for testing
data = pd.read_csv('data/sample_employee_data.csv')
print("Sample data loaded:", data.shape)

# Load preprocessors
with open('models/preprocessors.pkl', 'rb') as f:
    preprocessors = pickle.load(f)

with open('models/feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

# Test with a small sample
test_sample = data.sample(min(20, len(data))).copy()
X_test = test_sample.drop('Attrition', axis=1)
y_test = test_sample['Attrition']

# Preprocess test data
for feature, le in preprocessors['label_encoders'].items():
    if feature in X_test.columns:
        X_test[feature] = le.transform(X_test[feature])

X_test_scaled = preprocessors['scaler'].transform(X_test[feature_names])

# Test models
models = {
    'Decision Tree': 'decision_tree_model.pkl',
    'Naive Bayes': 'naive_bayes_model.pkl', 
    'Logistic Regression': 'logistic_regression_model.pkl',
    'Random Forest': 'random_forest_model.pkl'
}

results = {}
print("\n📊 MODEL PERFORMANCE:")
print("=" * 40)

for name, filename in models.items():
    try:
        with open(f'models/{filename}', 'rb') as f:
            model = pickle.load(f)
        
        predictions = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, predictions)
        results[name] = accuracy
        
        print(f"{name}: {accuracy:.3f} ({accuracy*100:.1f}%)")
        
    except Exception as e:
        print(f"{name}: Error - {e}")

# Find best model
if results:
    best_model_name = max(results.keys(), key=lambda x: results[x])
    best_accuracy = results[best_model_name]
    
    print(f"\n🏆 BEST MODEL: {best_model_name}")
    print(f"   Accuracy: {best_accuracy:.3f} ({best_accuracy*100:.1f}%)")
    print(f"   File: {models[best_model_name]}")