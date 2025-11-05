"""
Test the new app defaults for high risk
"""
import pandas as pd
import pickle

# Load model components
with open('models/random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/preprocessors.pkl', 'rb') as f:
    preprocessors = pickle.load(f)
with open('models/feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

print("🔥 TESTING NEW APP DEFAULTS FOR HIGH RISK")
print("=" * 50)

# Test with new defaults
new_defaults = pd.DataFrame({
    'Age': [25],  # Young
    'BusinessTravel': ['Travel_Frequently'],  # High risk
    'DailyRate': [300],  # Low
    'Department': ['Sales'],
    'DistanceFromHome': [30],  # Far
    'Education': [1],  # Low
    'EnvironmentSatisfaction': [1],  # Worst
    'Gender': ['Female'],
    'HourlyRate': [30],  # Low
    'JobInvolvement': [1],  # Low
    'JobLevel': [1],  # Entry level
    'JobRole': ['Sales Representative'],
    'JobSatisfaction': [1],  # Worst
    'MaritalStatus': ['Single'],
    'MonthlyIncome': [1500],  # Very low
    'MonthlyRate': [5000],  # Lower
    'NumCompaniesWorked': [8],  # Job hopper
    'OverTime': ['Yes'],  # Overworked
    'PercentSalaryHike': [11],  # Minimum
    'PerformanceRating': [3],
    'RelationshipSatisfaction': [1],  # Poor
    'StockOptionLevel': [0],  # None
    'TotalWorkingYears': [2],  # Low
    'TrainingTimesLastYear': [0],  # None
    'WorkLifeBalance': [1],  # Worst
    'YearsAtCompany': [1],  # New
    'YearsInCurrentRole': [1],
    'YearsSinceLastPromotion': [10],  # Long time
    'YearsWithCurrManager': [1]
})

# Apply preprocessing
for feature, le in preprocessors['label_encoders'].items():
    if feature in new_defaults.columns:
        try:
            new_defaults[feature] = le.transform(new_defaults[feature])
        except:
            print(f"Warning: {feature} value not recognized")

# Scale and predict
input_scaled = preprocessors['scaler'].transform(new_defaults[feature_names])
probability = model.predict_proba(input_scaled)[0]
attrition_prob = probability[1] * 100

print(f"🎯 NEW APP DEFAULTS RISK: {attrition_prob:.1f}%")

if attrition_prob > 70:
    print("🔴 HIGH RISK - Success!")
elif attrition_prob > 30:
    print("🟡 MEDIUM RISK - Much better!")
else:
    print("🟢 LOW RISK - Still needs work")

print(f"\n📊 COMPARISON:")
print(f"Old defaults: ~20% risk")
print(f"New defaults: {attrition_prob:.1f}% risk")
print(f"Improvement: +{attrition_prob-20:.1f} percentage points")

print(f"\n🎯 NOW TRY THESE SETTINGS IN THE APP:")
print("=" * 50)
print("✅ Age: 22-25")
print("✅ Monthly Income: $1,000-1,500")
print("✅ Job Level: 1")
print("✅ Job Satisfaction: 1")
print("✅ Environment Satisfaction: 1")
print("✅ Work-Life Balance: 1")
print("✅ Job Involvement: 1")
print("✅ Overtime: Yes")
print("✅ Daily Rate: 200-400")
print("✅ Hourly Rate: 20-35")
print("✅ Distance from Home: 30+ km")
print("✅ Years Since Last Promotion: 8-15")
print("✅ Performance Rating: 3-4 (undervalued high performer)")

print(f"\nThis should give you 40-60% risk! 🎯")