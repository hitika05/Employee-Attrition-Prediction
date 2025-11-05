"""
Test the exact profile that should give highest risk
matching the app's input form
"""
import pandas as pd
import pickle
import os

# Load model components
with open('models/random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/preprocessors.pkl', 'rb') as f:
    preprocessors = pickle.load(f)
with open('models/feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

def test_exact_profile(profile_dict, name):
    """Test exact profile as the app would process it"""
    # Create DataFrame exactly like the app does
    input_data = pd.DataFrame({
        'Age': [profile_dict['age']],
        'BusinessTravel': ['Travel_Rarely'],
        'DailyRate': [1000],  # Default value from app
        'Department': [profile_dict['department']],
        'DistanceFromHome': [profile_dict['distance_from_home']],
        'Education': [3],
        'EnvironmentSatisfaction': [profile_dict['environment_satisfaction']],
        'Gender': [profile_dict['gender']],
        'HourlyRate': [65],  # Default value from app
        'JobInvolvement': [3],
        'JobLevel': [profile_dict['job_level']],
        'JobRole': [profile_dict['job_role']],
        'JobSatisfaction': [profile_dict['job_satisfaction']],
        'MaritalStatus': [profile_dict['marital_status']],
        'MonthlyIncome': [profile_dict['monthly_income']],
        'MonthlyRate': [15000],  # Default value from app
        'NumCompaniesWorked': [2],
        'OverTime': ['No'],
        'PercentSalaryHike': [profile_dict['percent_salary_hike']],
        'PerformanceRating': [profile_dict['performance_rating']],
        'RelationshipSatisfaction': [3],
        'StockOptionLevel': [1],
        'TotalWorkingYears': [profile_dict['total_working_years']],
        'TrainingTimesLastYear': [3],
        'WorkLifeBalance': [3],
        'YearsAtCompany': [profile_dict['years_at_company']],
        'YearsInCurrentRole': [2],
        'YearsSinceLastPromotion': [profile_dict['years_since_last_promotion']],
        'YearsWithCurrManager': [2]
    })
    
    # Apply preprocessing exactly like the app
    for feature, le in preprocessors['label_encoders'].items():
        if feature in input_data.columns:
            try:
                input_data[feature] = le.transform(input_data[feature])
            except:
                print(f"Warning: {feature} value not recognized")
    
    # Scale the data
    input_scaled = preprocessors['scaler'].transform(input_data[feature_names])
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]
    attrition_prob = probability[1] * 100
    
    print(f"{name}: {attrition_prob:.1f}% risk")
    return attrition_prob

print("🔍 TESTING EXACT HIGH-RISK PROFILES FOR THE APP")
print("=" * 60)

# Profile 1: What you currently have (approximately)
current_profile = {
    'age': 18,
    'gender': 'Male',
    'marital_status': 'Single', 
    'distance_from_home': 29,
    'department': 'Sales',
    'job_role': 'Sales Executive',
    'monthly_income': 1000,  # Very low
    'job_level': 2,
    'percent_salary_hike': 15,
    'total_working_years': 5,
    'years_at_company': 3,
    'years_since_last_promotion': 15,
    'performance_rating': 4,
    'environment_satisfaction': 1,
    'job_satisfaction': 1
}

# Profile 2: Ultra extreme settings
extreme_profile = {
    'age': 25,
    'gender': 'Male',
    'marital_status': 'Single',
    'distance_from_home': 50,  # Maximum
    'department': 'Sales',
    'job_role': 'Sales Executive',
    'monthly_income': 1000,  # Minimum possible
    'job_level': 1,  # Entry level
    'percent_salary_hike': 10,  # Minimum
    'total_working_years': 1,  # Minimum
    'years_at_company': 0,  # Just started
    'years_since_last_promotion': 15,  # Never promoted
    'performance_rating': 4,  # High performer but not rewarded
    'environment_satisfaction': 1,  # Worst
    'job_satisfaction': 1  # Worst
}

# Profile 3: Different job role
sales_rep_profile = {
    'age': 22,
    'gender': 'Female',
    'marital_status': 'Single',
    'distance_from_home': 50,
    'department': 'Sales',
    'job_role': 'Sales Representative',  # Lower role
    'monthly_income': 1000,
    'job_level': 1,
    'percent_salary_hike': 10,
    'total_working_years': 1,
    'years_at_company': 0,
    'years_since_last_promotion': 10,
    'performance_rating': 3,
    'environment_satisfaction': 1,
    'job_satisfaction': 1
}

# Test all profiles
profiles = [
    ("Your Current Settings", current_profile),
    ("Ultra Extreme Settings", extreme_profile),
    ("Sales Rep Profile", sales_rep_profile)
]

max_risk = 0
best_profile = None

for name, profile in profiles:
    risk = test_exact_profile(profile, name)
    if risk > max_risk:
        max_risk = risk
        best_profile = (name, profile)

print(f"\n🏆 HIGHEST RISK FOUND: {max_risk:.1f}%")

if best_profile:
    print(f"\n🎯 EXACT SETTINGS FOR HIGHEST RISK:")
    print("=" * 50)
    profile = best_profile[1]
    print(f"Age: {profile['age']}")
    print(f"Gender: {profile['gender']}")
    print(f"Marital Status: {profile['marital_status']}")
    print(f"Distance from Home: {profile['distance_from_home']} km")
    print(f"Department: {profile['department']}")
    print(f"Job Role: {profile['job_role']}")
    print(f"Monthly Income: ${profile['monthly_income']}")
    print(f"Job Level: {profile['job_level']}")
    print(f"Percent Salary Hike: {profile['percent_salary_hike']}%")
    print(f"Total Working Years: {profile['total_working_years']}")
    print(f"Years at Company: {profile['years_at_company']}")
    print(f"Years Since Last Promotion: {profile['years_since_last_promotion']}")
    print(f"Performance Rating: {profile['performance_rating']}")
    print(f"Environment Satisfaction: {profile['environment_satisfaction']}")
    print(f"Job Satisfaction: {profile['job_satisfaction']}")

# Check the default values that might be affecting results
print(f"\n🔍 APP'S DEFAULT VALUES THAT MIGHT LOWER RISK:")
print("=" * 50)
print("DailyRate: 1000 (medium value)")
print("HourlyRate: 65 (medium value)")
print("MonthlyRate: 15000 (medium value)")
print("Education: 3 (medium)")
print("JobInvolvement: 3 (medium)")
print("RelationshipSatisfaction: 3 (medium)")
print("WorkLifeBalance: 3 (medium)")
print("TrainingTimesLastYear: 3 (medium)")
print("StockOptionLevel: 1 (some benefits)")
print("OverTime: 'No' (not overworked)")

print(f"\n💡 TO GET HIGHER RISK, THE APP NEEDS THESE CHANGES:")
print("=" * 50)
print("✅ Add DailyRate slider: Set to 100-500 (very low)")
print("✅ Add HourlyRate slider: Set to 20-30 (very low)")  
print("✅ Add OverTime option: Set to 'Yes'")
print("✅ Add WorkLifeBalance slider: Set to 1")
print("✅ Add JobInvolvement slider: Set to 1")
print("✅ Lower MonthlyRate default to 5000")
print("✅ Set StockOptionLevel to 0")