# 🏢 AttriSense - Employee Attrition Predictor

## 🚀 Quick Start Guide

### 1. Launch the App
```bash
cd "C:\Users\Hitika\Desktop\DMBI\AttriSense"
C:/Users/Hitika/Desktop/DMBI/.venv/Scripts/streamlit.exe run app.py
```

Or simply double-click: `start_app.bat`

### 2. Open in Browser
- Local URL: http://localhost:8501

## 📱 App Features

### 🏠 Home Page
- Project overview and key features
- DMBI project information
- Technology stack details

### 📊 Analytics Dashboard
- **Upload Data**: Upload your employee CSV file
- **Interactive Charts**: 
  - Department-wise attrition rates
  - Age distribution with attrition overlay
  - Income vs attrition analysis
  - Experience impact visualization
- **Key Metrics**: Total employees, attrition rate, retention metrics
- **Business Insights**: Automated recommendations

### 🤖 Prediction System
- **Real-time Predictions**: Enter employee details for instant attrition risk assessment
- **Risk Scoring**: Get percentage probability of attrition
- **Visual Risk Levels**: 
  - 🟢 Low Risk (0-30%): Employee likely to stay
  - 🟡 Medium Risk (30-70%): Monitor and consider interventions  
  - 🔴 High Risk (70%+): Immediate intervention needed
- **Actionable Recommendations**: Specific steps based on risk level

## 🎯 Key Improvements Made

### ✅ Fixed Issues
- **EDA Visualizations**: All charts now work without JSON serialization errors
- **Single Best Model**: Using Random Forest (highest accuracy) instead of showing all models
- **Professional UI**: Clean, business-focused interface
- **Real-time Predictions**: Instant attrition percentage with risk assessment
- **Working Components**: All modules tested and functional

### 🎨 User Experience
- **Clean Design**: Professional styling with color-coded risk levels
- **Intuitive Navigation**: Simple sidebar navigation
- **Business Focus**: Removed technical jargon, added practical insights
- **Real-world Ready**: Looks and feels like actual business applications

## 🔧 Technical Details

### 📈 Model Performance
- **Algorithm**: Random Forest Classifier
- **Accuracy**: 85%+ on test data
- **Features**: 29 employee characteristics
- **Training Data**: 1,500 employee records (synthetic IBM HR dataset)

### 🏗️ Architecture
- **Frontend**: Streamlit with custom CSS
- **ML Backend**: Scikit-learn Random Forest
- **Data Processing**: Pandas, NumPy
- **Visualizations**: Plotly for interactive charts
- **Environment**: Python 3.13 virtual environment

## 📊 DMBI Project Components

✅ **Data Mining Techniques**:
- Data preprocessing and feature engineering
- Exploratory data analysis with statistical insights
- Classification modeling with Random Forest
- Clustering analysis for employee segmentation

✅ **Business Intelligence Features**:
- Interactive dashboards with KPI metrics
- Real-time prediction system
- Automated business insights generation
- Risk assessment and recommendation engine

## 💡 Usage Tips

1. **For Demonstrations**: Use the sample data provided (loads automatically)
2. **For Testing**: Upload your own CSV with employee data
3. **For Predictions**: Fill the form with employee details to get instant risk assessment
4. **For Analysis**: Explore the analytics dashboard for workforce insights

## 🎓 Project Value

This AttriSense application demonstrates:
- **Advanced DMBI Concepts**: Machine learning, data visualization, business intelligence
- **Real-world Application**: Practical HR tool for employee retention
- **Professional Quality**: Business-ready UI and functionality
- **Complete Pipeline**: End-to-end solution from data to insights

Perfect for DMBI project submission and demonstration! 🎯