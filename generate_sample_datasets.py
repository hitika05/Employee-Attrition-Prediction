"""
Generate multiple sample CSV datasets for testing AttriSense
"""
import pandas as pd
import numpy as np
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def create_high_attrition_dataset():
    """Create a dataset with higher attrition rates (30%+)"""
    n_employees = 100
    
    data = []
    for i in range(n_employees):
        # Create profiles that are more likely to leave
        age = np.random.choice([22, 23, 24, 25, 26, 27, 28, 29, 30], p=[0.15, 0.15, 0.15, 0.15, 0.1, 0.1, 0.1, 0.05, 0.05])
        
        # Higher chance of attrition for certain conditions
        attrition_prob = 0.1  # Base probability
        
        # Age factor
        if age < 25:
            attrition_prob += 0.2
        elif age < 30:
            attrition_prob += 0.1
            
        monthly_income = np.random.randint(1000, 8000)
        if monthly_income < 3000:
            attrition_prob += 0.25
        elif monthly_income < 5000:
            attrition_prob += 0.1
            
        job_satisfaction = np.random.randint(1, 5)
        if job_satisfaction <= 2:
            attrition_prob += 0.3
        elif job_satisfaction == 3:
            attrition_prob += 0.1
            
        environment_satisfaction = np.random.randint(1, 5)
        if environment_satisfaction <= 2:
            attrition_prob += 0.2
            
        distance = np.random.randint(1, 50)
        if distance > 25:
            attrition_prob += 0.15
            
        # Cap probability at 0.8
        attrition_prob = min(attrition_prob, 0.8)
        
        attrition = 'Yes' if np.random.random() < attrition_prob else 'No'
        
        employee = {
            'Age': age,
            'Attrition': attrition,
            'BusinessTravel': np.random.choice(['Travel_Rarely', 'Travel_Frequently', 'Non-Travel'], p=[0.6, 0.3, 0.1]),
            'DailyRate': np.random.randint(100, 1500),
            'Department': np.random.choice(['Sales', 'Research & Development', 'Human Resources'], p=[0.5, 0.4, 0.1]),
            'DistanceFromHome': distance,
            'Education': np.random.randint(1, 5),
            'EducationField': np.random.choice(['Life Sciences', 'Medical', 'Marketing', 'Technical Degree', 'Other']),
            'EmployeeCount': 1,
            'EmployeeNumber': i + 1,
            'EnvironmentSatisfaction': environment_satisfaction,
            'Gender': np.random.choice(['Male', 'Female']),
            'HourlyRate': np.random.randint(20, 100),
            'JobInvolvement': np.random.randint(1, 5),
            'JobLevel': np.random.randint(1, 5),
            'JobRole': np.random.choice(['Sales Executive', 'Sales Representative', 'Research Scientist', 'Laboratory Technician', 'Manager']),
            'JobSatisfaction': job_satisfaction,
            'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced'], p=[0.4, 0.5, 0.1]),
            'MonthlyIncome': monthly_income,
            'MonthlyRate': np.random.randint(2000, 25000),
            'NumCompaniesWorked': np.random.randint(0, 10),
            'Over18': 'Y',
            'OverTime': np.random.choice(['Yes', 'No'], p=[0.4, 0.6]),
            'PercentSalaryHike': np.random.randint(10, 25),
            'PerformanceRating': np.random.randint(1, 5),
            'RelationshipSatisfaction': np.random.randint(1, 5),
            'StandardHours': 80,
            'StockOptionLevel': np.random.randint(0, 4),
            'TotalWorkingYears': np.random.randint(0, 30),
            'TrainingTimesLastYear': np.random.randint(0, 6),
            'WorkLifeBalance': np.random.randint(1, 5),
            'YearsAtCompany': np.random.randint(0, 20),
            'YearsInCurrentRole': np.random.randint(0, 15),
            'YearsSinceLastPromotion': np.random.randint(0, 15),
            'YearsWithCurrManager': np.random.randint(0, 15)
        }
        data.append(employee)
    
    return pd.DataFrame(data)

def create_tech_startup_dataset():
    """Create a dataset simulating a tech startup environment"""
    n_employees = 80
    
    data = []
    for i in range(n_employees):
        age = np.random.randint(22, 45)
        
        # Tech startup characteristics
        department = np.random.choice(['Research & Development', 'Sales', 'Human Resources'], p=[0.7, 0.25, 0.05])
        job_role = np.random.choice(['Research Scientist', 'Laboratory Technician', 'Sales Executive', 'Manager', 'Sales Representative'])
        
        # Higher income but potentially higher stress
        monthly_income = np.random.randint(4000, 15000)
        
        # Young workforce, high performance pressure
        performance_rating = np.random.choice([3, 4], p=[0.3, 0.7])  # High performers
        
        # Startup culture - long hours, high intensity
        overtime = np.random.choice(['Yes', 'No'], p=[0.7, 0.3])
        work_life_balance = np.random.randint(1, 4)  # Generally poor work-life balance
        
        # Attrition based on burnout and opportunity
        attrition_prob = 0.15
        if age < 30 and monthly_income > 8000:
            attrition_prob += 0.2  # Young high earners get better offers
        if overtime == 'Yes' and work_life_balance <= 2:
            attrition_prob += 0.25  # Burnout
        if performance_rating == 4 and np.random.random() < 0.3:
            attrition_prob += 0.15  # High performers get poached
            
        attrition = 'Yes' if np.random.random() < attrition_prob else 'No'
        
        employee = {
            'Age': age,
            'Attrition': attrition,
            'BusinessTravel': np.random.choice(['Travel_Rarely', 'Travel_Frequently'], p=[0.7, 0.3]),
            'DailyRate': np.random.randint(800, 2000),
            'Department': department,
            'DistanceFromHome': np.random.randint(1, 30),
            'Education': np.random.choice([3, 4, 5], p=[0.2, 0.5, 0.3]),  # Higher education
            'EducationField': np.random.choice(['Technical Degree', 'Life Sciences', 'Medical'], p=[0.6, 0.3, 0.1]),
            'EmployeeCount': 1,
            'EmployeeNumber': i + 1,
            'EnvironmentSatisfaction': np.random.randint(2, 5),  # Generally positive environment
            'Gender': np.random.choice(['Male', 'Female'], p=[0.6, 0.4]),
            'HourlyRate': np.random.randint(50, 150),
            'JobInvolvement': np.random.randint(2, 5),  # High involvement
            'JobLevel': np.random.randint(1, 4),
            'JobRole': job_role,
            'JobSatisfaction': np.random.randint(2, 5),
            'MaritalStatus': np.random.choice(['Single', 'Married'], p=[0.6, 0.4]),
            'MonthlyIncome': monthly_income,
            'MonthlyRate': np.random.randint(10000, 30000),
            'NumCompaniesWorked': np.random.randint(1, 5),
            'Over18': 'Y',
            'OverTime': overtime,
            'PercentSalaryHike': np.random.randint(15, 30),  # Higher raises
            'PerformanceRating': performance_rating,
            'RelationshipSatisfaction': np.random.randint(2, 5),
            'StandardHours': 80,
            'StockOptionLevel': np.random.randint(1, 4),  # Stock options common
            'TotalWorkingYears': np.random.randint(1, 20),
            'TrainingTimesLastYear': np.random.randint(2, 8),  # Lots of training
            'WorkLifeBalance': work_life_balance,
            'YearsAtCompany': np.random.randint(0, 8),  # Young company
            'YearsInCurrentRole': np.random.randint(0, 5),
            'YearsSinceLastPromotion': np.random.randint(0, 4),  # Fast promotions
            'YearsWithCurrManager': np.random.randint(0, 5)
        }
        data.append(employee)
    
    return pd.DataFrame(data)

def create_traditional_company_dataset():
    """Create a dataset for a traditional, stable company"""
    n_employees = 120
    
    data = []
    for i in range(n_employees):
        age = np.random.randint(25, 65)
        
        # Traditional company - more stable, older workforce
        years_at_company = np.random.randint(1, 25)
        total_working_years = max(years_at_company, np.random.randint(5, 35))
        
        # More conservative compensation
        monthly_income = np.random.randint(2500, 12000)
        
        # Lower attrition generally, but issues with career stagnation
        attrition_prob = 0.08
        
        years_since_promotion = np.random.randint(0, 20)
        if years_since_promotion > 8:
            attrition_prob += 0.15  # Career stagnation
            
        if age > 50 and years_at_company > 15:
            attrition_prob -= 0.05  # Loyal long-term employees
            
        job_satisfaction = np.random.randint(1, 5)
        if job_satisfaction <= 2:
            attrition_prob += 0.2
            
        attrition = 'Yes' if np.random.random() < attrition_prob else 'No'
        
        employee = {
            'Age': age,
            'Attrition': attrition,
            'BusinessTravel': np.random.choice(['Travel_Rarely', 'Non-Travel', 'Travel_Frequently'], p=[0.6, 0.3, 0.1]),
            'DailyRate': np.random.randint(400, 1200),
            'Department': np.random.choice(['Research & Development', 'Sales', 'Human Resources'], p=[0.4, 0.4, 0.2]),
            'DistanceFromHome': np.random.randint(1, 40),
            'Education': np.random.randint(2, 5),
            'EducationField': np.random.choice(['Life Sciences', 'Technical Degree', 'Marketing', 'Medical', 'Other']),
            'EmployeeCount': 1,
            'EmployeeNumber': i + 1,
            'EnvironmentSatisfaction': np.random.randint(2, 5),
            'Gender': np.random.choice(['Male', 'Female']),
            'HourlyRate': np.random.randint(35, 85),
            'JobInvolvement': np.random.randint(2, 5),
            'JobLevel': np.random.randint(1, 5),
            'JobRole': np.random.choice(['Manager', 'Research Scientist', 'Sales Executive', 'Laboratory Technician', 'Human Resources']),
            'JobSatisfaction': job_satisfaction,
            'MaritalStatus': np.random.choice(['Married', 'Single', 'Divorced'], p=[0.6, 0.3, 0.1]),
            'MonthlyIncome': monthly_income,
            'MonthlyRate': np.random.randint(8000, 20000),
            'NumCompaniesWorked': np.random.randint(1, 6),
            'Over18': 'Y',
            'OverTime': np.random.choice(['No', 'Yes'], p=[0.7, 0.3]),
            'PercentSalaryHike': np.random.randint(11, 20),
            'PerformanceRating': np.random.randint(2, 5),
            'RelationshipSatisfaction': np.random.randint(2, 5),
            'StandardHours': 80,
            'StockOptionLevel': np.random.randint(0, 3),
            'TotalWorkingYears': total_working_years,
            'TrainingTimesLastYear': np.random.randint(0, 4),
            'WorkLifeBalance': np.random.randint(2, 5),
            'YearsAtCompany': years_at_company,
            'YearsInCurrentRole': np.random.randint(0, min(15, years_at_company)),
            'YearsSinceLastPromotion': years_since_promotion,
            'YearsWithCurrManager': np.random.randint(0, min(10, years_at_company))
        }
        data.append(employee)
    
    return pd.DataFrame(data)

def create_crisis_company_dataset():
    """Create a dataset for a company in crisis (layoffs, financial issues)"""
    n_employees = 60
    
    data = []
    for i in range(n_employees):
        age = np.random.randint(24, 55)
        
        # Crisis scenario - high stress, low morale, high attrition
        attrition_prob = 0.4  # Very high base rate
        
        # Lower compensation due to company issues
        monthly_income = np.random.randint(1500, 6000)
        
        # Low satisfaction across the board
        job_satisfaction = np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2])
        environment_satisfaction = np.random.choice([1, 2, 3], p=[0.5, 0.3, 0.2])
        work_life_balance = np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2])
        
        # Performance pressure
        performance_rating = np.random.choice([2, 3, 4], p=[0.3, 0.5, 0.2])
        
        # More overtime due to layoffs
        overtime = np.random.choice(['Yes', 'No'], p=[0.6, 0.4])
        
        if job_satisfaction == 1:
            attrition_prob += 0.2
        if environment_satisfaction == 1:
            attrition_prob += 0.15
        if overtime == 'Yes' and work_life_balance <= 2:
            attrition_prob += 0.1
            
        attrition = 'Yes' if np.random.random() < min(attrition_prob, 0.8) else 'No'
        
        employee = {
            'Age': age,
            'Attrition': attrition,
            'BusinessTravel': np.random.choice(['Travel_Rarely', 'Non-Travel'], p=[0.8, 0.2]),  # Reduced travel
            'DailyRate': np.random.randint(200, 800),
            'Department': np.random.choice(['Sales', 'Research & Development', 'Human Resources'], p=[0.5, 0.4, 0.1]),
            'DistanceFromHome': np.random.randint(1, 45),
            'Education': np.random.randint(1, 5),
            'EducationField': np.random.choice(['Life Sciences', 'Technical Degree', 'Marketing', 'Other']),
            'EmployeeCount': 1,
            'EmployeeNumber': i + 1,
            'EnvironmentSatisfaction': environment_satisfaction,
            'Gender': np.random.choice(['Male', 'Female']),
            'HourlyRate': np.random.randint(25, 60),
            'JobInvolvement': np.random.randint(1, 4),
            'JobLevel': np.random.randint(1, 4),
            'JobRole': np.random.choice(['Sales Representative', 'Sales Executive', 'Research Scientist', 'Laboratory Technician']),
            'JobSatisfaction': job_satisfaction,
            'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced']),
            'MonthlyIncome': monthly_income,
            'MonthlyRate': np.random.randint(5000, 15000),
            'NumCompaniesWorked': np.random.randint(1, 8),
            'Over18': 'Y',
            'OverTime': overtime,
            'PercentSalaryHike': np.random.randint(10, 15),  # Minimal raises
            'PerformanceRating': performance_rating,
            'RelationshipSatisfaction': np.random.randint(1, 4),
            'StandardHours': 80,
            'StockOptionLevel': np.random.randint(0, 2),  # Few benefits
            'TotalWorkingYears': np.random.randint(1, 25),
            'TrainingTimesLastYear': np.random.randint(0, 2),  # Reduced training
            'WorkLifeBalance': work_life_balance,
            'YearsAtCompany': np.random.randint(0, 15),
            'YearsInCurrentRole': np.random.randint(0, 10),
            'YearsSinceLastPromotion': np.random.randint(2, 15),  # Frozen promotions
            'YearsWithCurrManager': np.random.randint(0, 8)
        }
        data.append(employee)
    
    return pd.DataFrame(data)

# Generate all datasets
print("🏭 GENERATING SAMPLE DATASETS FOR ATTRISENSE")
print("=" * 50)

# Dataset 1: High Attrition Company
high_attrition_df = create_high_attrition_dataset()
high_attrition_df.to_csv('data/high_attrition_company.csv', index=False)
attrition_rate1 = (high_attrition_df['Attrition'] == 'Yes').mean() * 100
print(f"✅ High Attrition Company: {len(high_attrition_df)} employees, {attrition_rate1:.1f}% attrition")

# Dataset 2: Tech Startup
tech_startup_df = create_tech_startup_dataset()
tech_startup_df.to_csv('data/tech_startup_employees.csv', index=False)
attrition_rate2 = (tech_startup_df['Attrition'] == 'Yes').mean() * 100
print(f"✅ Tech Startup: {len(tech_startup_df)} employees, {attrition_rate2:.1f}% attrition")

# Dataset 3: Traditional Company
traditional_df = create_traditional_company_dataset()
traditional_df.to_csv('data/traditional_corporation.csv', index=False)
attrition_rate3 = (traditional_df['Attrition'] == 'Yes').mean() * 100
print(f"✅ Traditional Corporation: {len(traditional_df)} employees, {attrition_rate3:.1f}% attrition")

# Dataset 4: Company in Crisis
crisis_df = create_crisis_company_dataset()
crisis_df.to_csv('data/company_in_crisis.csv', index=False)
attrition_rate4 = (crisis_df['Attrition'] == 'Yes').mean() * 100
print(f"✅ Company in Crisis: {len(crisis_df)} employees, {attrition_rate4:.1f}% attrition")

print(f"\n📁 FILES CREATED:")
print("=" * 50)
print("1. data/high_attrition_company.csv - Company with retention issues")
print("2. data/tech_startup_employees.csv - Fast-paced startup environment") 
print("3. data/traditional_corporation.csv - Stable, established company")
print("4. data/company_in_crisis.csv - Company facing major challenges")

print(f"\n🎯 TESTING RECOMMENDATIONS:")
print("=" * 50)
print("📈 Upload 'high_attrition_company.csv' to see HIGH risk patterns")
print("🚀 Upload 'tech_startup_employees.csv' for burnout scenarios")
print("🏢 Upload 'traditional_corporation.csv' for career stagnation issues")
print("⚠️ Upload 'company_in_crisis.csv' for extreme attrition scenarios")

print(f"\n✨ Each dataset has different characteristics:")
print("- Different age distributions")
print("- Varying compensation levels") 
print("- Different satisfaction patterns")
print("- Unique attrition drivers")
print("- Realistic business scenarios")