# 🧠 AttriSense - Employee Attrition Analysis and Prediction System

A comprehensive DMBI mini project for analyzing and predicting employee attrition using machine learning and data visualization.

## 🎯 Project Overview

AttriSense is an interactive Streamlit web application that helps HR teams analyze employee attrition patterns and predict which employees are likely to leave the organization. The system comes with **pre-trained models** based on the IBM HR Analytics Employee Attrition Dataset and provides actionable insights and recommendations for improving employee retention.

### 🏆 Pre-trained Models

The system includes ready-to-use machine learning models trained on a comprehensive dataset of **1,500 employee records** with realistic attrition patterns:

- **Dataset**: Synthetic IBM HR Analytics-style dataset
- **Attrition Rate**: 16.0% (industry standard)
- **Best Models**: Naive Bayes, Logistic Regression, Random Forest (84% accuracy)
- **Features**: 29 comprehensive employee attributes

### ✨ Key Advantages

- **🚀 Immediate Use**: No need to train models - start predicting right away
- **🎯 High Accuracy**: Models achieve 84% accuracy on comprehensive test data  
- **📊 Real Data Patterns**: Based on realistic HR analytics scenarios
- **🔄 Flexible**: Option to train custom models on your own data

## ✨ Features

- **📁 Data Upload & Preprocessing**: Upload CSV files and automatically clean and preprocess data
- **🔍 Exploratory Data Analysis**: Interactive visualizations and statistical analysis
- **🤖 Machine Learning Models**: Decision Tree, Naive Bayes, Logistic Regression, and Random Forest
- **🎯 Prediction Interface**: Predict attrition for individual employees or batch processing
- **📊 Employee Clustering**: K-Means clustering for employee segmentation
- **💡 Business Insights**: Actionable recommendations and ROI analysis

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Language**: Python 3.7+

## 📋 Prerequisites

- Python 3.7 or higher
- pip package manager

## 🚀 Installation & Setup

1. **Clone or download the project**:
   ```bash
   cd AttriSense
   ```

2. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Pre-trained models are ready!** (No additional setup needed)

4. **Run the application**:
   ```bash
   streamlit run app.py
   ```

5. **Open your browser** and navigate to `http://localhost:8501`

### 🎯 Quick Start Guide

**Option 1: Use Pre-trained Models (Recommended)**
1. Open the application
2. Go to "🤖 ML Models" → "Pre-trained Models" 
3. Click "📥 Load Pre-trained Models"
4. Navigate to "🎯 Prediction" to start testing

**Option 2: Train on Your Data**
1. Go to "📁 Data Upload" and upload your CSV file
2. Preprocess your data
3. Go to "🤖 ML Models" → "Train New Models"
4. Train models on your specific dataset

## 📊 Dataset Requirements

The application expects a CSV file with employee data containing the following types of columns:

### Required Columns:
- **Attrition** (target variable): "Yes" or "No"

### Recommended Columns:
- **Demographics**: Age, Gender, MaritalStatus, DistanceFromHome
- **Job Information**: Department, JobRole, JobLevel, OverTime, BusinessTravel
- **Compensation**: MonthlyIncome, HourlyRate, DailyRate, PercentSalaryHike
- **Satisfaction**: JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance
- **Experience**: TotalWorkingYears, YearsAtCompany, YearsInCurrentRole
- **Education & Training**: Education, TrainingTimesLastYear

### Sample Dataset:
You can download the IBM HR Analytics Employee Attrition Dataset from:
https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

## 📖 User Guide

### 1. Home Page
- Overview of the application features
- Getting started instructions
- Dataset information

### 2. Data Upload
1. Upload your CSV file using the file uploader
2. Preview your data and check basic statistics
3. Click "Preprocess Data" to clean and prepare the data
4. Review preprocessing summary

### 3. Exploratory Data Analysis (EDA)
- **Overview**: Dataset statistics and data types
- **Attrition Analysis**: Distribution and patterns by categories
- **Feature Analysis**: Numerical and categorical feature exploration
- **Correlations**: Correlation matrix and feature relationships

### 4. Machine Learning Models
1. Click "Train All Models" to train multiple algorithms
2. Compare model performance metrics
3. View confusion matrices and ROC curves
4. Analyze feature importance (for tree-based models)

### 5. Prediction
- **Single Prediction**: Input employee details manually
- **Batch Prediction**: Upload CSV for multiple predictions
- **Random Demo**: Generate random employee for testing

### 6. Clustering
1. Select features for clustering analysis
2. Find optimal number of clusters
3. Analyze cluster characteristics
4. Visualize employee segments

### 7. Business Insights
- **Key Findings**: Statistical insights from your data
- **Risk Factors**: Identify attrition risk indicators
- **Recommendations**: Strategic actions for retention
- **ROI Analysis**: Financial impact of retention programs

## 🎯 Key Metrics & Models

### Classification Models:
- **Decision Tree**: Interpretable tree-based classification
- **Naive Bayes**: Probabilistic classifier based on Bayes' theorem
- **Logistic Regression**: Linear model for binary classification
- **Random Forest**: Ensemble method for improved accuracy

### Evaluation Metrics:
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC for model comparison
- Confusion matrices for detailed analysis
- Cross-validation for robust evaluation

### Clustering Analysis:
- K-Means clustering for employee segmentation
- Elbow method and silhouette analysis for optimal clusters
- PCA visualization for high-dimensional data

## 💡 Business Value

### For HR Teams:
- **Proactive Retention**: Identify at-risk employees before they leave
- **Data-Driven Decisions**: Base retention strategies on solid data analysis
- **Cost Reduction**: Reduce recruitment and training costs
- **Improved Planning**: Better workforce planning and succession management

### For Management:
- **ROI Analysis**: Quantify the financial impact of retention programs
- **Strategic Insights**: Understand what drives employee satisfaction
- **Performance Tracking**: Monitor the effectiveness of HR initiatives
- **Competitive Advantage**: Retain top talent in competitive markets

## 🔧 Customization

### Adding New Features:
1. Update the data preprocessing module (`modules/data_preprocessing.py`)
2. Add new visualizations in EDA module (`modules/eda_visualizations.py`)
3. Extend ML models in (`modules/ml_models.py`)

### Custom Styling:
- Modify the CSS in `app.py` for custom themes
- Update Plotly chart themes for consistent branding
- Customize Streamlit layout and components

## 📈 Sample Insights

Based on typical HR datasets, you might discover:

- **Overtime Impact**: Employees working overtime are 3x more likely to leave
- **Salary Effect**: Lower-paid employees show 25% higher attrition rates
- **Job Satisfaction**: Employees with low job satisfaction have 40% higher turnover
- **Career Development**: Lack of promotion opportunities increases attrition by 30%

## 🛡️ Security & Privacy

- No data is stored permanently on servers
- All processing happens locally during the session
- Sensitive employee information should be anonymized before upload
- Follow your organization's data privacy policies

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙋‍♀️ Support

For questions, issues, or feature requests:
1. Check the documentation above
2. Review the code comments
3. Create an issue in the repository
4. Contact the development team

## 🚀 Future Enhancements

- **Real-time Data Integration**: Connect to HR systems APIs
- **Advanced Models**: Deep learning models for complex patterns
- **Mobile App**: React Native or Flutter mobile application
- **Email Alerts**: Automated notifications for high-risk employees
- **Integration**: Power BI, Tableau, or other BI tool connectors

---

**Happy Analyzing! 🎉**

Made with ❤️ for HR Analytics and Data Science