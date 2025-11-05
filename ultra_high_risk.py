"""
Try to find ultra high-risk profiles by testing more extreme combinations
"""
import pandas as pd
import pickle
import numpy as np

# Load model components
with open('models/random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/preprocessors.pkl', 'rb') as f:
    preprocessors = pickle.load(f)
with open('models/feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

def test_profile(profile_dict, name):
    """Test a profile and return risk percentage"""
    profile_df = pd.DataFrame([profile_dict])
    profile_processed = profile_df.copy()
    
    # Apply label encoders
    for feature, le in preprocessors['label_encoders'].items():
        if feature in profile_processed.columns:
            try:
                profile_processed[feature] = le.transform(profile_processed[feature])
            except:
                profile_processed[feature] = 0
    
    # Scale data
    profile_scaled = preprocessors['scaler'].transform(profile_processed[feature_names])
    probability = model.predict_proba(profile_scaled)[0]
    attrition_prob = probability[1] * 100
    
    print(f"{name}: {attrition_prob:.1f}%")
    return attrition_prob

print("🎯 SEARCHING FOR ULTRA HIGH-RISK PROFILES")
print("=" * 50)

# Based on feature importance, let's focus on the top factors:
# DailyRate, MonthlyRate, MonthlyIncome, HourlyRate, Age

ultra_low_compensation = {
    'Age': 25,
    'BusinessTravel': 'Travel_Frequently',
    'DailyRate': 102,  # Minimum from data range
    'Department': 'Sales',
    'DistanceFromHome': 29,
    'Education': 1,
    'EnvironmentSatisfaction': 1,
    'Gender': 'Male',
    'HourlyRate': 30,  # Very low
    'JobInvolvement': 1,
    'JobLevel': 1,
    'JobRole': 'Sales Representative',
    'JobSatisfaction': 1,
    'MaritalStatus': 'Single',
    'MonthlyIncome': 1009,  # Near minimum
    'MonthlyRate': 2094,  # Very low
    'NumCompaniesWorked': 9,
    'OverTime': 'Yes',
    'PercentSalaryHike': 11,
    'PerformanceRating': 3,
    'RelationshipSatisfaction': 1,
    'StockOptionLevel': 0,
    'TotalWorkingYears': 1,
    'TrainingTimesLastYear': 0,
    'WorkLifeBalance': 1,
    'YearsAtCompany': 0,
    'YearsInCurrentRole': 0,
    'YearsSinceLastPromotion': 15,
    'YearsWithCurrManager': 0
}

# Try variations
variations = []

# Variation 1: Ultra young
var1 = ultra_low_compensation.copy()
var1['Age'] = 18
variations.append(("Ultra Young + Low Pay", var1))

# Variation 2: Slightly older but still underpaid
var2 = ultra_low_compensation.copy()
var2['Age'] = 35
var2['MonthlyIncome'] = 1200
variations.append(("Mid-career + Ultra Low Pay", var2))

# Variation 3: High performer but terrible conditions
var3 = ultra_low_compensation.copy()
var3['PerformanceRating'] = 4
var3['MonthlyIncome'] = 1500
variations.append(("High Performer + Bad Treatment", var3))

# Variation 4: Focus on the most important features
var4 = {
    'Age': 22,
    'BusinessTravel': 'Travel_Frequently',
    'DailyRate': 102,  # Absolute minimum
    'Department': 'Sales',
    'DistanceFromHome': 29,
    'Education': 1,
    'EnvironmentSatisfaction': 1,
    'Gender': 'Female',
    'HourlyRate': 30,
    'JobInvolvement': 1,
    'JobLevel': 1,
    'JobRole': 'Sales Representative',
    'JobSatisfaction': 1,
    'MaritalStatus': 'Single',
    'MonthlyIncome': 1009,  # Absolute minimum
    'MonthlyRate': 2094,  # Absolute minimum
    'NumCompaniesWorked': 9,
    'OverTime': 'Yes',
    'PercentSalaryHike': 11,
    'PerformanceRating': 3,
    'RelationshipSatisfaction': 1,
    'StockOptionLevel': 0,
    'TotalWorkingYears': 1,
    'TrainingTimesLastYear': 0,
    'WorkLifeBalance': 1,
    'YearsAtCompany': 0,
    'YearsInCurrentRole': 0,
    'YearsSinceLastPromotion': 15,
    'YearsWithCurrManager': 0
}
variations.append(("All Minimum Feature Values", var4))

# Test all variations
max_risk = 0
best_profile = None

for name, profile in variations:
    risk = test_profile(profile, name)
    if risk > max_risk:
        max_risk = risk
        best_profile = (name, profile)

print(f"\n🏆 MAXIMUM RISK ACHIEVED: {max_risk:.1f}%")

# The model might be conservative. Let's check the actual training data ranges
print("\n" + "=" * 50)
print("📊 ANALYSIS: Why High Risk is Hard to Achieve")
print("=" * 50)

sample_data = pd.read_csv('data/sample_employee_data.csv')
attrition_yes = sample_data[sample_data['Attrition'] == 'Yes']
attrition_no = sample_data[sample_data['Attrition'] == 'No']

print(f"Employees who left: {len(attrition_yes)}")
print(f"Employees who stayed: {len(attrition_no)}")
print(f"Base attrition rate: {len(attrition_yes)/len(sample_data)*100:.1f}%")

if len(attrition_yes) > 0:
    print(f"\nAverage characteristics of those who LEFT:")
    print(f"  Age: {attrition_yes['Age'].mean():.1f}")
    print(f"  Monthly Income: ${attrition_yes['MonthlyIncome'].mean():.0f}")
    print(f"  Years at Company: {attrition_yes['YearsAtCompany'].mean():.1f}")

print(f"\n💡 The model was likely trained on data where:")
print(f"   - Base attrition rate was around 16% (realistic)")
print(f"   - Most predictions will be in 10-50% range")
print(f"   - Very few cases exceed 70% risk")

print(f"\n🎯 TO GET MEDIUM-TO-HIGH RISK (30-50%), USE:")
print("=" * 50)
print("✅ Age: 22-25")
print("✅ Monthly Income: $1,000-1,500")  
print("✅ Job Satisfaction: 1")
print("✅ Environment Satisfaction: 1")
print("✅ Distance from Home: 25-29 km")
print("✅ Department: Sales")
print("✅ Job Role: Sales Representative")
print("✅ Years Since Last Promotion: 10-15")
print("✅ Performance Rating: 3-4")
print("✅ Total Working Years: 1-2")
print("✅ Marital Status: Single")

if best_profile:
    print(f"\n🏅 BEST PROFILE FOUND ({best_profile[0]}):")
    profile = best_profile[1]
    print(f"   Age: {profile['Age']}")
    print(f"   Monthly Income: ${profile['MonthlyIncome']}")
    print(f"   Job Satisfaction: {profile['JobSatisfaction']}")
    print(f"   Environment Satisfaction: {profile['EnvironmentSatisfaction']}")
    print(f"   Distance from Home: {profile['DistanceFromHome']} km")
    print(f"   Performance Rating: {profile['PerformanceRating']}")
    print(f"   Years Since Last Promotion: {profile['YearsSinceLastPromotion']}")