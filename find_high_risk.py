"""
Find extreme high-risk combinations by testing various scenarios
"""
import pandas as pd
import pickle
import numpy as np

# Load the model components
with open('models/random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('models/preprocessors.pkl', 'rb') as f:
    preprocessors = pickle.load(f)

with open('models/feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

print("🔍 FINDING EXTREME HIGH-RISK COMBINATIONS")
print("=" * 50)

# Test extreme combinations
test_cases = []

# Case 1: Extremely low compensation + bad conditions
case1 = {
    'Age': 28,
    'BusinessTravel': 'Travel_Frequently',
    'DailyRate': 200,  # Extremely low
    'Department': 'Sales',
    'DistanceFromHome': 29,  # Max distance
    'Education': 1,  # Minimum education
    'EnvironmentSatisfaction': 1,  # Worst
    'Gender': 'Male',
    'HourlyRate': 20,  # Very low
    'JobInvolvement': 1,  # Worst
    'JobLevel': 1,  # Entry level
    'JobRole': 'Sales Representative',
    'JobSatisfaction': 1,  # Worst
    'MaritalStatus': 'Single',
    'MonthlyIncome': 1500,  # Extremely low
    'MonthlyRate': 5000,  # Low
    'NumCompaniesWorked': 8,  # Job hopper
    'OverTime': 'Yes',
    'PercentSalaryHike': 11,  # Minimum
    'PerformanceRating': 3,
    'RelationshipSatisfaction': 1,  # Worst
    'StockOptionLevel': 0,  # None
    'TotalWorkingYears': 5,
    'TrainingTimesLastYear': 0,  # None
    'WorkLifeBalance': 1,  # Worst
    'YearsAtCompany': 1,
    'YearsInCurrentRole': 1,
    'YearsSinceLastPromotion': 10,  # Very long
    'YearsWithCurrManager': 0
}

# Case 2: Young, overworked, underpaid
case2 = {
    'Age': 22,
    'BusinessTravel': 'Travel_Frequently',
    'DailyRate': 300,
    'Department': 'Sales',
    'DistanceFromHome': 25,
    'Education': 2,
    'EnvironmentSatisfaction': 1,
    'Gender': 'Female',
    'HourlyRate': 25,
    'JobInvolvement': 1,
    'JobLevel': 1,
    'JobRole': 'Sales Representative',
    'JobSatisfaction': 1,
    'MaritalStatus': 'Single',
    'MonthlyIncome': 2000,
    'MonthlyRate': 6000,
    'NumCompaniesWorked': 2,
    'OverTime': 'Yes',
    'PercentSalaryHike': 11,
    'PerformanceRating': 4,  # High performer but not rewarded
    'RelationshipSatisfaction': 1,
    'StockOptionLevel': 0,
    'TotalWorkingYears': 2,
    'TrainingTimesLastYear': 0,
    'WorkLifeBalance': 1,
    'YearsAtCompany': 1,
    'YearsInCurrentRole': 1,
    'YearsSinceLastPromotion': 5,
    'YearsWithCurrManager': 1
}

# Case 3: All minimum values
case3 = {
    'Age': 18,
    'BusinessTravel': 'Travel_Frequently',
    'DailyRate': 100,  # Absolute minimum
    'Department': 'Sales',
    'DistanceFromHome': 29,
    'Education': 1,
    'EnvironmentSatisfaction': 1,
    'Gender': 'Male',
    'HourlyRate': 15,  # Absolute minimum
    'JobInvolvement': 1,
    'JobLevel': 1,
    'JobRole': 'Sales Representative',
    'JobSatisfaction': 1,
    'MaritalStatus': 'Single',
    'MonthlyIncome': 1000,  # Absolute minimum
    'MonthlyRate': 3000,  # Very low
    'NumCompaniesWorked': 9,
    'OverTime': 'Yes',
    'PercentSalaryHike': 10,  # Minimum possible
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

cases = [
    ("Extremely Underpaid", case1),
    ("Young Overworked Star", case2),
    ("Absolute Minimum Values", case3)
]

highest_risk = 0
best_profile = None

for name, case in cases:
    # Convert to DataFrame
    profile_df = pd.DataFrame([case])
    
    # Apply preprocessing
    profile_processed = profile_df.copy()
    
    # Apply label encoders
    for feature, le in preprocessors['label_encoders'].items():
        if feature in profile_processed.columns:
            try:
                profile_processed[feature] = le.transform(profile_processed[feature])
            except ValueError as e:
                print(f"Warning: {feature} value {profile_processed[feature].iloc[0]} not seen in training")
                # Use the most common class (0)
                profile_processed[feature] = 0
    
    # Scale the data
    profile_scaled = preprocessors['scaler'].transform(profile_processed[feature_names])
    
    # Make prediction
    probability = model.predict_proba(profile_scaled)[0]
    attrition_prob = probability[1] * 100
    
    print(f"\n📊 {name}:")
    print(f"   Attrition Risk: {attrition_prob:.1f}%")
    
    if attrition_prob > highest_risk:
        highest_risk = attrition_prob
        best_profile = (name, case)
    
    if attrition_prob > 70:
        print("   🔴 HIGH RISK")
    elif attrition_prob > 30:
        print("   🟡 MEDIUM RISK")
    else:
        print("   🟢 LOW RISK")

print(f"\n🏆 HIGHEST RISK FOUND: {highest_risk:.1f}%")
if best_profile:
    print(f"Profile: {best_profile[0]}")

# Let's also try to find patterns in the sample data
print("\n" + "=" * 50)
print("📈 ANALYZING SAMPLE DATA FOR HIGH-RISK PATTERNS")
print("=" * 50)

try:
    sample_data = pd.read_csv('data/sample_employee_data.csv')
    
    # Find employees who left
    if 'Attrition' in sample_data.columns:
        left_employees = sample_data[sample_data['Attrition'] == 'Yes']
        print(f"\nFound {len(left_employees)} employees who left:")
        
        if len(left_employees) > 0:
            print("\n🔍 Common characteristics of employees who left:")
            print(f"Average Age: {left_employees['Age'].mean():.1f}")
            print(f"Average Monthly Income: ${left_employees['MonthlyIncome'].mean():.0f}")
            print(f"Average Years at Company: {left_employees['YearsAtCompany'].mean():.1f}")
            
            if 'JobSatisfaction' in left_employees.columns:
                print(f"Average Job Satisfaction: {left_employees['JobSatisfaction'].mean():.1f}")
            
            # Most common department
            if 'Department' in left_employees.columns:
                top_dept = left_employees['Department'].mode()
                if len(top_dept) > 0:
                    print(f"Most common department: {top_dept.iloc[0]}")
            
            # Show an actual example
            example = left_employees.iloc[0]
            print(f"\n📋 EXAMPLE OF EMPLOYEE WHO LEFT:")
            print(f"Age: {example['Age']}")
            print(f"Department: {example.get('Department', 'N/A')}")
            print(f"Monthly Income: ${example['MonthlyIncome']}")
            print(f"Years at Company: {example['YearsAtCompany']}")
            if 'JobSatisfaction' in example:
                print(f"Job Satisfaction: {example['JobSatisfaction']}")
    
except Exception as e:
    print(f"Error reading sample data: {e}")

print("\n" + "=" * 60)
print("🎯 RECOMMENDED HIGH-RISK PROFILE FOR TESTING:")
print("=" * 60)
print("To get the HIGHEST risk prediction, use these values:")
print("🔸 Age: 22-28 (young employees)")
print("🔸 Monthly Income: $1,500-2,500 (very low)")
print("🔸 Job Satisfaction: 1 (Very Dissatisfied)")
print("🔸 Environment Satisfaction: 1 (Very Dissatisfied)")
print("🔸 Work-Life Balance: 1 (Poor)")
print("🔸 Distance from Home: 25-29 km (far)")
print("🔸 Department: Sales")
print("🔸 Job Role: Sales Representative")
print("🔸 Job Level: 1 (Entry level)")
print("🔸 Performance Rating: 4 (high performer but undervalued)")
print("🔸 Years Since Last Promotion: 5+ years")
print("🔸 Total Working Years: 1-5 years")
print("🔸 Marital Status: Single")