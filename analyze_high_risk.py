"""
High Risk Employee Profile Analysis
Find what characteristics lead to high attrition risk
"""
import pandas as pd
import pickle
import numpy as np

print("🔍 ANALYZING HIGH-RISK EMPLOYEE CHARACTERISTICS")
print("=" * 60)

# Load the model and preprocessors
try:
    with open('models/random_forest_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    with open('models/preprocessors.pkl', 'rb') as f:
        preprocessors = pickle.load(f)
    
    with open('models/feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    
    print("✅ Model and preprocessors loaded successfully")
    
    # Get feature importance from Random Forest
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n🎯 TOP 10 MOST IMPORTANT FEATURES FOR ATTRITION:")
    print("-" * 50)
    for i, row in feature_importance.head(10).iterrows():
        print(f"{row['feature']:25s}: {row['importance']:.4f}")
    
    # Test different high-risk profiles
    print("\n🚨 HIGH-RISK EMPLOYEE PROFILES:")
    print("=" * 50)
    
    # Profile 1: Young, Low Income, Unhappy
    profile1 = pd.DataFrame({
        'Age': [25],
        'BusinessTravel': ['Travel_Frequently'],
        'DailyRate': [500],  # Low daily rate
        'Department': ['Sales'],
        'DistanceFromHome': [25],  # Far from home
        'Education': [1],  # Lower education
        'EnvironmentSatisfaction': [1],  # Very unsatisfied
        'Gender': ['Male'],
        'HourlyRate': [30],  # Low hourly rate
        'JobInvolvement': [1],  # Low involvement
        'JobLevel': [1],  # Entry level
        'JobRole': ['Sales Representative'],
        'JobSatisfaction': [1],  # Very unsatisfied
        'MaritalStatus': ['Single'],
        'MonthlyIncome': [2500],  # Low income
        'MonthlyRate': [8000],
        'NumCompaniesWorked': [5],  # Job hopper
        'OverTime': ['Yes'],  # Working overtime
        'PercentSalaryHike': [11],  # Low salary hike
        'PerformanceRating': [3],  # Average performance
        'RelationshipSatisfaction': [1],  # Poor relationships
        'StockOptionLevel': [0],  # No stock options
        'TotalWorkingYears': [3],  # Limited experience
        'TrainingTimesLastYear': [1],  # Little training
        'WorkLifeBalance': [1],  # Poor work-life balance
        'YearsAtCompany': [1],  # New to company
        'YearsInCurrentRole': [1],
        'YearsSinceLastPromotion': [5],  # No recent promotion
        'YearsWithCurrManager': [0]
    })
    
    # Profile 2: Mid-career, Overworked, Undervalued
    profile2 = pd.DataFrame({
        'Age': [35],
        'BusinessTravel': ['Travel_Frequently'],
        'DailyRate': [800],
        'Department': ['Research & Development'],
        'DistanceFromHome': [20],
        'Education': [3],
        'EnvironmentSatisfaction': [2],  # Dissatisfied
        'Gender': ['Female'],
        'HourlyRate': [40],
        'JobInvolvement': [2],  # Low involvement
        'JobLevel': [2],
        'JobRole': ['Research Scientist'],
        'JobSatisfaction': [1],  # Very unsatisfied
        'MaritalStatus': ['Married'],
        'MonthlyIncome': [4000],  # Below market rate
        'MonthlyRate': [12000],
        'NumCompaniesWorked': [3],
        'OverTime': ['Yes'],  # Working overtime
        'PercentSalaryHike': [12],  # Low salary hike
        'PerformanceRating': [4],  # High performance but not rewarded
        'RelationshipSatisfaction': [2],
        'StockOptionLevel': [0],
        'TotalWorkingYears': [10],
        'TrainingTimesLastYear': [1],  # Little development
        'WorkLifeBalance': [1],  # Poor work-life balance
        'YearsAtCompany': [5],
        'YearsInCurrentRole': [4],
        'YearsSinceLastPromotion': [4],  # Stagnant career
        'YearsWithCurrManager': [3]
    })
    
    # Profile 3: Experienced but Burned Out
    profile3 = pd.DataFrame({
        'Age': [45],
        'BusinessTravel': ['Travel_Frequently'],
        'DailyRate': [1200],
        'Department': ['Sales'],
        'DistanceFromHome': [30],  # Long commute
        'Education': [4],
        'EnvironmentSatisfaction': [1],  # Very unsatisfied
        'Gender': ['Male'],
        'HourlyRate': [80],
        'JobInvolvement': [1],  # Disengaged
        'JobLevel': [3],
        'JobRole': ['Sales Executive'],
        'JobSatisfaction': [1],  # Very unsatisfied
        'MaritalStatus': ['Divorced'],
        'MonthlyIncome': [8000],
        'MonthlyRate': [18000],
        'NumCompaniesWorked': [6],  # Frequent job changes
        'OverTime': ['Yes'],
        'PercentSalaryHike': [13],
        'PerformanceRating': [3],
        'RelationshipSatisfaction': [1],  # Poor relationships
        'StockOptionLevel': [1],
        'TotalWorkingYears': [20],
        'TrainingTimesLastYear': [0],  # No development
        'WorkLifeBalance': [1],  # Poor work-life balance
        'YearsAtCompany': [2],  # Recent hire
        'YearsInCurrentRole': [1],
        'YearsSinceLastPromotion': [6],  # Long time without promotion
        'YearsWithCurrManager': [1]
    })
    
    profiles = [
        ("Young & Unhappy", profile1),
        ("Mid-career & Undervalued", profile2), 
        ("Experienced & Burned Out", profile3)
    ]
    
    for name, profile in profiles:
        # Preprocess the profile
        profile_processed = profile.copy()
        
        # Apply label encoders
        for feature, le in preprocessors['label_encoders'].items():
            if feature in profile_processed.columns:
                profile_processed[feature] = le.transform(profile_processed[feature])
        
        # Scale the data
        profile_scaled = preprocessors['scaler'].transform(profile_processed[feature_names])
        
        # Make prediction
        prediction = model.predict(profile_scaled)[0]
        probability = model.predict_proba(profile_scaled)[0]
        attrition_prob = probability[1] * 100
        
        print(f"\n📊 {name}:")
        print(f"   Attrition Risk: {attrition_prob:.1f}%")
        
        if attrition_prob > 70:
            print("   🔴 HIGH RISK")
        elif attrition_prob > 30:
            print("   🟡 MEDIUM RISK")
        else:
            print("   🟢 LOW RISK")
    
    print("\n" + "=" * 60)
    print("💡 KEY FACTORS FOR HIGH ATTRITION RISK:")
    print("=" * 60)
    print("🔸 Low job satisfaction (1-2 out of 4)")
    print("🔸 Poor work-life balance (1 out of 4)")
    print("🔸 Low environment satisfaction")
    print("🔸 Frequent overtime (OverTime = Yes)")
    print("🔸 Low salary relative to market")
    print("🔸 Frequent business travel")
    print("🔸 Long commute distance")
    print("🔸 Multiple previous companies")
    print("🔸 Long time since last promotion")
    print("🔸 Low training opportunities")
    print("🔸 Poor relationship satisfaction")
    print("🔸 Entry-level positions with low growth")
    
    print("\n🎯 TO TEST HIGH RISK IN THE APP, USE:")
    print("=" * 60)
    print("✅ Age: 25-35 (younger employees)")
    print("✅ Job Satisfaction: 1 (Very Dissatisfied)")
    print("✅ Environment Satisfaction: 1") 
    print("✅ Performance Rating: 3 (meets expectations but not rewarded)")
    print("✅ Monthly Income: 2500-4000 (below market)")
    print("✅ Department: Sales (typically higher turnover)")
    print("✅ Job Role: Sales Representative or Research Scientist")
    print("✅ Distance from Home: 20+ km")
    print("✅ Marital Status: Single or Divorced")
    print("✅ Years Since Last Promotion: 3+ years")
    print("✅ Total Working Years: 3-10 (early to mid career)")
    
except Exception as e:
    print(f"❌ Error: {e}")