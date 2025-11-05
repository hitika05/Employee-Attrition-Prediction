import streamlit as st
import pandas as pd
import pickle
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from modules.eda_visualizations import EDAVisualizer
from modules.clustering import ClusteringAnalysis
from modules.association_rules import AssociationRuleMining

# Page configuration
st.set_page_config(
    page_title="AttriSense - Employee Attrition Predictor",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
/* Main theme */
.main {
    padding-top: 1rem;
}

/* Enhanced header styling */
.main-header {
    background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
    color: white;
    text-align: center;
    padding: 3rem 2rem;
    border-radius: 20px;
    margin-bottom: 2rem;
    box-shadow: 0 8px 25px rgba(0,0,0,0.15);
}

.main-header h1 {
    font-size: 3.5rem;
    margin: 0;
    font-weight: 800;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
}

.main-header .subtitle {
    font-size: 1.3rem;
    margin-top: 0.8rem;
    opacity: 0.95;
    font-weight: 300;
}

/* Feature cards */
.feature-card {
    background: white;
    border-radius: 15px;
    padding: 2rem;
    margin: 1rem 0;
    box-shadow: 0 5px 15px rgba(0,0,0,0.08);
    border: 1px solid #e9ecef;
    transition: all 0.3s ease;
    position: relative;
}

.feature-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 10px 30px rgba(0,0,0,0.15);
    border-color: #2a5298;
}

.feature-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
    border-radius: 15px 15px 0 0;
}

.feature-card h3 {
    color: #1e3c72;
    margin-top: 0;
    font-size: 1.4rem;
    font-weight: 600;
}

.feature-card p {
    color: #6c757d;
    line-height: 1.6;
    margin-bottom: 0;
}

/* Stats cards */
.stat-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    text-align: center;
    padding: 2rem;
    border-radius: 15px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.15);
    transition: transform 0.3s ease;
}

.stat-card:hover {
    transform: translateY(-3px);
}

.stat-card h2 {
    font-size: 3rem;
    margin: 0;
    font-weight: 700;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
}

.stat-card p {
    margin: 0.8rem 0 0 0;
    opacity: 0.9;
    font-size: 1.1rem;
}

/* Tech stack pills */
.tech-pill {
    display: inline-block;
    background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
    color: #2c3e50;
    padding: 0.5rem 1rem;
    margin: 0.25rem;
    border-radius: 25px;
    font-size: 0.9rem;
    font-weight: 600;
    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
}

/* Button styling */
.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.75rem 2rem;
    font-weight: 600;
    font-size: 1rem;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0,0,0,0.3);
}

/* Metric container */
.metric-container {
    background: white;
    border-radius: 12px;
    padding: 1.5rem;
    box-shadow: 0 3px 10px rgba(0,0,0,0.1);
    text-align: center;
    border: 1px solid #e9ecef;
}

/* Enhanced prediction results */
.prediction-result {
    padding: 2rem;
    border-radius: 15px;
    margin: 1.5rem 0;
    text-align: center;
    font-weight: 600;
    font-size: 1.2rem;
    box-shadow: 0 5px 15px rgba(0,0,0,0.1);
}

.prediction-result.high-risk {
    background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
    color: white;
    border: 2px solid #e55039;
}

.prediction-result.medium-risk {
    background: linear-gradient(135deg, #ffa726 0%, #fb8c00 100%);
    color: white;
    border: 2px solid #f57c00;
}

.prediction-result.low-risk {
    background: linear-gradient(135deg, #66bb6a 0%, #43a047 100%);
    color: white;
    border: 2px solid #388e3c;
}

/* Navigation enhancement */
.css-1d391kg {
    background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    border-radius: 0 15px 15px 0;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background: #f8f9fa;
    padding: 5px;
    border-radius: 10px;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px;
    padding: 0.75rem 1.5rem;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
}

/* Success/Info/Warning styling */
.stSuccess {
    background: linear-gradient(90deg, #56ab2f 0%, #a8e6cf 100%);
    color: white;
    border-radius: 10px;
}

.stInfo {
    background: linear-gradient(90deg, #74b9ff 0%, #0984e3 100%);
    color: white;
    border-radius: 10px;
}

.stWarning {
    background: linear-gradient(90deg, #fdcb6e 0%, #e17055 100%);
    color: white;
    border-radius: 10px;
}

/* Hero section */
.hero-section {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 4rem 2rem;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 3rem;
    box-shadow: 0 10px 30px rgba(0,0,0,0.2);
}

.hero-section h1 {
    font-size: 4rem;
    margin: 0;
    font-weight: 800;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
}

.hero-section p {
    font-size: 1.3rem;
    margin: 1rem 0;
    opacity: 0.95;
}

/* Animated elements */
@keyframes fadeInUp {
    from {
        opacity: 0;
        transform: translateY(30px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.fade-in-up {
    animation: fadeInUp 0.6s ease-out;
}
</style>
""", unsafe_allow_html=True)

class AttriSenseApp:
    def __init__(self):
        self.model = None
        self.preprocessors = None
        self.feature_names = None
        # Set base directory for models
        import os
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.models_dir = os.path.join(self.base_dir, 'models')
        self.load_model()
    
    def load_model(self):
        """Load the best performing model (Random Forest)"""
        try:
            model_path = os.path.join(self.models_dir, 'random_forest_model.pkl')
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            
            preprocessor_path = os.path.join(self.models_dir, 'preprocessors.pkl')
            with open(preprocessor_path, 'rb') as f:
                self.preprocessors = pickle.load(f)
            
            features_path = os.path.join(self.models_dir, 'feature_names.pkl')
            with open(features_path, 'rb') as f:
                self.feature_names = pickle.load(f)
            
            st.sidebar.success(" AI Model Loaded Successfully")
            return True
        except Exception as e:
            st.sidebar.error(f" Error loading model: {e}")
            return False
    
    def preprocess_input(self, input_data):
        """Preprocess input data for prediction"""
        try:
            # Apply label encoders
            for feature, le in self.preprocessors['label_encoders'].items():
                if feature in input_data.columns:
                    input_data[feature] = le.transform(input_data[feature])
            
            # Scale features
            input_scaled = self.preprocessors['scaler'].transform(input_data[self.feature_names])
            return input_scaled
        except Exception as e:
            st.error(f"Preprocessing error: {e}")
            return None
    
    def predict_attrition(self, input_data):
        """Make prediction and return probability"""
        try:
            processed_data = self.preprocess_input(input_data)
            if processed_data is not None:
                prediction = self.model.predict(processed_data)[0]
                probability = self.model.predict_proba(processed_data)[0]
                
                # Convert prediction back to Yes/No
                pred_label = 'Yes' if prediction == 1 else 'No'
                attrition_prob = probability[1] * 100  # Probability of attrition
                
                return pred_label, attrition_prob
        except Exception as e:
            st.error(f"Prediction error: {e}")
            return None, None
    
    def show_home_page(self):
        """Display home page"""
        
        st.markdown("""
        <div class="hero-section">
            <h1>AttriSense</h1>
            <p>Employee Attrition Prediction Platform</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### Features")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="feature-card">
                <h3>Analytics</h3>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="feature-card">
                <h3>Clustering</h3>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="feature-card">
                <h3>Prediction</h3>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="feature-card">
                <h3>Association Rules</h3>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="feature-card">
                <h3>Insights</h3>
            </div>
            """, unsafe_allow_html=True)
    
    def show_analytics_page(self):
        """Display analytics dashboard"""
        st.markdown("## Analytics Dashboard")
        
        uploaded_file = st.file_uploader("Upload Employee Dataset", type=['csv'])
        
        if uploaded_file is not None:
            try:
                data = pd.read_csv(uploaded_file)
                st.success(f"Data loaded: {len(data)} employees")
                
                eda = EDAVisualizer()
                eda.load_data(data)
                eda.show_overview()
                
            except Exception as e:
                st.error(f"Error loading data: {e}")
        else:
            st.info("Please upload a CSV file to begin analysis")
    
    def show_prediction_page(self):
        """Display prediction interface"""
        st.markdown("#  Employee Attrition Predictor")
        st.markdown("### Enter employee details to get real-time attrition risk assessment")
        
        if not self.model:
            st.error("Model not loaded. Please check the models directory.")
            return
        
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("** Personal Information**")
                age = st.slider("Age", 18, 65, 25)  # Default to young
                gender = st.selectbox("Gender", ["Male", "Female"])
                marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"], index=0)  # Default Single
                distance_from_home = st.slider("Distance from Home (km)", 1, 50, 30)  # Default far
                
                st.markdown("** Job Information**")
                department = st.selectbox("Department", [
                    "Sales", "Research & Development", "Human Resources"
                ])
                job_role = st.selectbox("Job Role", [
                    "Sales Representative", "Sales Executive", "Research Scientist", "Laboratory Technician",
                    "Manufacturing Director", "Healthcare Representative", "Manager",
                    "Research Director", "Human Resources"
                ], index=0)  # Default to Sales Rep
                
            with col2:
                st.markdown("** Compensation**")
                monthly_income = st.number_input("Monthly Income ($)", 1000, 20000, 1500)  # Default very low
                job_level = st.slider("Job Level", 1, 5, 1)  # Default entry level
                percent_salary_hike = st.slider("Last Salary Hike (%)", 10, 25, 11)  # Default minimum
                
                st.markdown("** Experience**")
                total_working_years = st.slider("Total Working Years", 0, 40, 2)  # Default low
                years_at_company = st.slider("Years at Company", 0, 40, 1)  # Default new
                years_since_last_promotion = st.slider("Years Since Last Promotion", 0, 15, 10)  # Default long time
                
                st.markdown("** Ratings**")
                performance_rating = st.slider("Performance Rating", 1, 4, 3)
                environment_satisfaction = st.slider("Environment Satisfaction", 1, 4, 1)  # Default to worst
                job_satisfaction = st.slider("Job Satisfaction", 1, 4, 1)  # Default to worst
                job_involvement = st.slider("Job Involvement", 1, 4, 1)  # Add this field
                work_life_balance = st.slider("Work-Life Balance", 1, 4, 1)  # Add this field
                
                st.markdown("** Work Conditions**")
                overtime = st.selectbox("Overtime", ["No", "Yes"], index=1)  # Default to Yes
                daily_rate = st.slider("Daily Rate ($)", 100, 1500, 300)  # Add this field
                hourly_rate = st.slider("Hourly Rate ($)", 20, 100, 30)  # Add this field
            
            submitted = st.form_submit_button(" Predict Attrition Risk", use_container_width=True)
            
            if submitted:
                # Create input dataframe
                input_data = pd.DataFrame({
                    'Age': [age],
                    'BusinessTravel': ['Travel_Frequently'],  # Higher risk
                    'DailyRate': [daily_rate],  # User input
                    'Department': [department],
                    'DistanceFromHome': [distance_from_home],
                    'Education': [1],  # Lower education = higher risk
                    'EnvironmentSatisfaction': [environment_satisfaction],
                    'Gender': [gender],
                    'HourlyRate': [hourly_rate],  # User input
                    'JobInvolvement': [job_involvement],  # User input
                    'JobLevel': [job_level],
                    'JobRole': [job_role],
                    'JobSatisfaction': [job_satisfaction],
                    'MaritalStatus': [marital_status],
                    'MonthlyIncome': [monthly_income],
                    'MonthlyRate': [5000],  # Lower = higher risk
                    'NumCompaniesWorked': [8],  # Job hopper = higher risk
                    'OverTime': [overtime],  # User input
                    'PercentSalaryHike': [percent_salary_hike],
                    'PerformanceRating': [performance_rating],
                    'RelationshipSatisfaction': [1],  # Poor relationships = higher risk
                    'StockOptionLevel': [0],  # No stock options = higher risk
                    'TotalWorkingYears': [total_working_years],
                    'TrainingTimesLastYear': [0],  # No training = higher risk
                    'WorkLifeBalance': [work_life_balance],  # User input
                    'YearsAtCompany': [years_at_company],
                    'YearsInCurrentRole': [max(1, years_at_company - 1)],  # Realistic
                    'YearsSinceLastPromotion': [years_since_last_promotion],
                    'YearsWithCurrManager': [max(1, years_at_company - 1)]  # Realistic
                })
                
                # Make prediction
                prediction, probability = self.predict_attrition(input_data)
                
                if prediction is not None:
                    # Risk factor analysis for better interpretation
                    risk_factors = []
                    
                    # Analyze high-risk combinations
                    if age <= 30:
                        risk_factors.append("Young & Mobile")
                    
                    if monthly_income <= 3000:
                        risk_factors.append("Below Market Pay")
                    
                    if job_level <= 2:
                        risk_factors.append("Limited Career Progress")
                    
                    if overtime == "Yes":
                        risk_factors.append("Work-Life Imbalance")
                    
                    if distance_from_home > 20:
                        risk_factors.append("Long Commute")
                    
                    if performance_rating <= 3:
                        risk_factors.append("Performance Concerns")
                    
                    if years_since_last_promotion > 5:
                        risk_factors.append("Promotion Stagnation")
                    
                    # Adjust prediction based on risk factor count
                    high_risk_count = len(risk_factors)
                    
                    # If multiple high-risk factors, adjust the interpretation
                    adjusted_probability = probability
                    interpretation_note = ""
                    
                    if high_risk_count >= 4:
                        adjusted_probability = max(probability, 45)  # Minimum 45% for high-risk profiles
                        interpretation_note = f" **Risk Adjustment**: {high_risk_count} major risk factors detected"
                    elif high_risk_count >= 6:
                        adjusted_probability = max(probability, 60)  # Minimum 60% for very high-risk
                        interpretation_note = f" **High Risk Profile**: {high_risk_count} critical risk factors"
                    
                    # Display results
                    st.markdown("---")
                    st.markdown("###  Prediction Results")
                    
                    if interpretation_note:
                        st.warning(interpretation_note)
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        if adjusted_probability != probability:
                            st.metric("Attrition Risk", f"{adjusted_probability:.1f}%", 
                                    delta=f"+{adjusted_probability-probability:.1f}% (adjusted)")
                        else:
                            st.metric("Attrition Risk", f"{probability:.1f}%")
                    
                    with col2:
                        risk_level = "High" if adjusted_probability > 70 else "Medium" if adjusted_probability > 30 else "Low"
                        st.metric("Risk Level", risk_level)
                    
                    with col3:
                        retention_prob = 100 - adjusted_probability
                        st.metric("Retention Probability", f"{retention_prob:.1f}%")
                    
                    # Show risk factors if any
                    if risk_factors:
                        st.markdown("** Identified Risk Factors:**")
                        cols = st.columns(3)
                        for i, factor in enumerate(risk_factors):
                            with cols[i % 3]:
                                st.markdown(f"• {factor}")
                    
                    # Risk assessment using adjusted probability
                    if adjusted_probability > 70:
                        st.markdown(f"""
                        <div class="prediction-result high-risk">
                             HIGH RISK: {adjusted_probability:.1f}% chance of attrition
                            <br>Immediate intervention recommended
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.markdown("** Recommended Actions:**")
                        st.markdown("- Schedule immediate retention discussion")
                        st.markdown("- Review compensation and benefits")
                        st.markdown("- Assess career development opportunities")
                        st.markdown("- Improve work-life balance initiatives")
                        
                    elif adjusted_probability > 30:
                        st.markdown(f"""
                        <div class="prediction-result medium-risk">
                             MEDIUM RISK: {adjusted_probability:.1f}% chance of attrition
                            <br>Monitor closely and consider interventions
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.markdown("** Suggested Actions:**")
                        st.markdown("- Regular check-ins with manager")
                        st.markdown("- Career development planning")
                        st.markdown("- Skills training opportunities")
                        
                    else:
                        st.markdown(f"""
                        <div class="prediction-result low-risk">
                             LOW RISK: {adjusted_probability:.1f}% chance of attrition
                            <br>Employee likely to stay
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.markdown("** Maintain Engagement:**")
                        st.markdown("- Continue current management approach")
                        st.markdown("- Recognition and appreciation programs")
                        st.markdown("- Opportunity for mentoring others")
    
    def show_clustering_page(self):
        """Display the employee clustering analysis page"""
        st.markdown("#  Employee Clustering Analysis")
        st.markdown("### Discover hidden patterns and segment your workforce")
        
        # Load data if not already loaded
        if not hasattr(self, 'data') or self.data is None:
            st.warning(" Please upload employee data first to perform clustering analysis")
            
            # File uploader for clustering
            uploaded_file = st.file_uploader(
                "Choose CSV file for clustering analysis",
                type=['csv'],
                help="Upload your employee dataset"
            )
            
            if uploaded_file is not None:
                try:
                    self.data = pd.read_csv(uploaded_file)
                    st.success(f" Data loaded successfully! {len(self.data)} employees")
                    
                    # Show basic info
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Employees", len(self.data))
                    with col2:
                        st.metric("Features", len(self.data.columns))
                    with col3:
                        if 'Attrition' in self.data.columns:
                            attrition_rate = (self.data['Attrition'] == 'Yes').mean() * 100
                            st.metric("Attrition Rate", f"{attrition_rate:.1f}%")
                        else:
                            st.metric("Data Type", "Employee Records")
                    
                except Exception as e:
                    st.error(f" Error loading data: {e}")
                    return
            else:
                st.info('Please upload a CSV file to begin analysis')
                return
        
        # If data is loaded, show clustering analysis
        if hasattr(self, 'data') and self.data is not None:
            # Initialize clustering analysis
            clustering = ClusteringAnalysis()
            clustering.load_data(self.data)
            
            # Show clustering interface
            st.markdown("---")
            clustering.perform_clustering_analysis()
    
    def show_association_rules_page(self):
        """Display the association rule mining page"""
        st.markdown("#  Association Rule Mining")
        st.markdown("### Discover hidden patterns and employee behavior insights")
        
        # Load data if not already loaded
        if not hasattr(self, 'data') or self.data is None:
            st.warning(" Please upload employee data first to perform association rule mining")
            
            # File uploader for association rules
            uploaded_file = st.file_uploader(
                "Choose CSV file for association rule mining",
                type=['csv'],
                help="Upload your employee dataset"
            )
            
            if uploaded_file is not None:
                try:
                    self.data = pd.read_csv(uploaded_file)
                    st.success(f" Data loaded successfully! {len(self.data)} employees")
                    
                    # Show basic info
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Employees", len(self.data))
                    with col2:
                        st.metric("Features", len(self.data.columns))
                    with col3:
                        if 'Attrition' in self.data.columns:
                            attrition_rate = (self.data['Attrition'] == 'Yes').mean() * 100
                            st.metric("Attrition Rate", f"{attrition_rate:.1f}%")
                        else:
                            st.metric("Data Type", "Employee Records")
                    
                except Exception as e:
                    st.error(f" Error loading data: {e}")
                    return
            else:
                st.info('Please upload a CSV file to begin analysis')
                return
        
        # If data is loaded, show association rule mining
        if hasattr(self, 'data') and self.data is not None:
            # Initialize association rule mining
            association_mining = AssociationRuleMining()
            association_mining.load_data(self.data)
            
            # Show association rule mining interface
            st.markdown("---")
            association_mining.perform_association_analysis()

def main():
    app = AttriSenseApp()
    
    st.sidebar.markdown("## Navigation")
    
    page = st.sidebar.radio(
        "", 
        ["Home", "Analytics", "Clustering", "Association Rules", "Prediction"]
    )
    
    if page == "Home":
        app.show_home_page()
    elif page == "Analytics":
        app.show_analytics_page()
    elif page == "Clustering":
        app.show_clustering_page()
    elif page == "Association Rules":
        app.show_association_rules_page()
    elif page == "Prediction":
        app.show_prediction_page()
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("**AttriSense** | DMBI Project")

if __name__ == "__main__":
    main()