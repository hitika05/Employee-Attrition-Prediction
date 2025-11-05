"""
Test script for AttriSense - Employee Attrition Analysis System
This script performs basic validation of the system components.
"""

import sys
import os
import pandas as pd
import numpy as np

# Add the project directory to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test if all required modules can be imported"""
    print("🔍 Testing imports...")
    
    try:
        # Test standard library imports
        import streamlit as st
        import pandas as pd
        import numpy as np
        import plotly.express as px
        import plotly.graph_objects as go
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # Test scikit-learn imports
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.naive_bayes import GaussianNB
        from sklearn.linear_model import LogisticRegression
        from sklearn.cluster import KMeans
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        
        print("✅ All standard imports successful")
        
        # Test custom module imports
        from modules.data_preprocessing import DataPreprocessor
        from modules.eda_visualizations import EDAVisualizer
        from modules.ml_models import MLModels
        from modules.clustering import ClusteringAnalysis
        from modules.prediction_interface import PredictionInterface
        from modules.insights_generator import InsightsGenerator
        
        print("✅ All custom module imports successful")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_sample_data():
    """Test if sample data can be loaded and processed"""
    print("\n📊 Testing sample data...")
    
    try:
        # Load sample data
        data_path = "data/sample_employee_data.csv"
        if os.path.exists(data_path):
            data = pd.read_csv(data_path)
            print(f"✅ Sample data loaded: {data.shape}")
            
            # Check required columns
            required_cols = ['Attrition', 'Age', 'MonthlyIncome']
            missing_cols = [col for col in required_cols if col not in data.columns]
            
            if missing_cols:
                print(f"⚠️ Missing columns: {missing_cols}")
            else:
                print("✅ All required columns present")
            
            return True
        else:
            print(f"❌ Sample data file not found: {data_path}")
            return False
            
    except Exception as e:
        print(f"❌ Error loading sample data: {e}")
        return False

def test_data_preprocessing():
    """Test data preprocessing functionality"""
    print("\n🧹 Testing data preprocessing...")
    
    try:
        from modules.data_preprocessing import DataPreprocessor
        
        # Create sample data for testing
        test_data = pd.DataFrame({
            'Age': [25, 30, 35, 40, 45],
            'Attrition': ['No', 'Yes', 'No', 'Yes', 'No'],
            'MonthlyIncome': [3000, 4000, 5000, 6000, 7000],
            'Department': ['Sales', 'HR', 'IT', 'Sales', 'IT'],
            'OverTime': ['No', 'Yes', 'No', 'Yes', 'No']
        })
        
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.preprocess_data(test_data)
        
        print(f"✅ Data preprocessing successful: {processed_data.shape}")
        return True
        
    except Exception as e:
        print(f"❌ Data preprocessing error: {e}")
        return False

def test_ml_models():
    """Test machine learning models"""
    print("\n🤖 Testing ML models...")
    
    try:
        from modules.ml_models import MLModels
        
        # Create sample data for testing
        test_data = pd.DataFrame({
            'Age': np.random.randint(20, 60, 100),
            'Attrition': np.random.choice([0, 1], 100),
            'MonthlyIncome': np.random.randint(2000, 10000, 100),
            'JobSatisfaction': np.random.randint(1, 5, 100),
            'OverTime': np.random.choice([0, 1], 100)
        })
        
        ml_models = MLModels(test_data)
        
        print("✅ ML models initialized successfully")
        return True
        
    except Exception as e:
        print(f"❌ ML models error: {e}")
        return False

def generate_test_report():
    """Generate a comprehensive test report"""
    print("\n" + "="*60)
    print("🧠 ATTRISENSE SYSTEM VALIDATION REPORT")
    print("="*60)
    
    tests = [
        ("Module Imports", test_imports),
        ("Sample Data", test_sample_data),
        ("Data Preprocessing", test_data_preprocessing),
        ("ML Models", test_ml_models)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    print("\n" + "="*60)
    print("📋 TEST SUMMARY")
    print("="*60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:.<40} {status}")
        if result:
            passed += 1
    
    print("-"*60)
    print(f"Total Tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Success Rate: {(passed/total)*100:.1f}%")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! System is ready for use.")
    else:
        print(f"\n⚠️ {total - passed} test(s) failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = generate_test_report()
    
    if success:
        print("\n🚀 NEXT STEPS:")
        print("1. Run: streamlit run app.py")
        print("2. Open: http://localhost:8501")
        print("3. Upload the sample data from data/sample_employee_data.csv")
        print("4. Explore all the features!")
    else:
        print("\n🔧 Please fix the failing tests before running the application.")