"""
Insights Generator Module for AttriSense
Generates business insights and recommendations based on employee attrition analysis.
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class InsightsGenerator:
    """Class to generate business insights and recommendations"""
    
    def __init__(self, data):
        self.data = data
        self.target_column = 'Attrition'
        
    def generate_insights(self):
        """Generate comprehensive business insights"""
        st.markdown("###  Business Insights & Recommendations")
        
        # Check if target column exists
        if self.target_column not in self.data.columns:
            st.error(f"Target column '{self.target_column}' not found. Cannot generate insights.")
            return
        
        # Generate different types of insights
        tab1, tab2, tab3, tab4 = st.tabs([
            " Key Findings", 
            " Risk Factors", 
            " Recommendations", 
            " ROI Analysis"
        ])
        
        with tab1:
            self._show_key_findings()
        
        with tab2:
            self._analyze_risk_factors()
        
        with tab3:
            self._generate_recommendations()
        
        with tab4:
            self._roi_analysis()
    
    def _show_key_findings(self):
        """Display key findings from the data analysis"""
        st.markdown("####  Key Findings")
        
        # Overall attrition statistics
        attrition_counts = self.data[self.target_column].value_counts()
        total_employees = len(self.data)
        attrition_rate = (attrition_counts.get('Yes', 0) / total_employees) * 100
        retention_rate = (attrition_counts.get('No', 0) / total_employees) * 100
        
        # Display key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Overall Attrition Rate",
                f"{attrition_rate:.1f}%",
                delta=f"{attrition_rate - 16:.1f}%" if attrition_rate < 16 else f"+{attrition_rate - 16:.1f}%",
                delta_color="inverse"
            )
        
        with col2:
            st.metric(
                "Retention Rate",
                f"{retention_rate:.1f}%",
                delta=f"{retention_rate - 84:.1f}%" if retention_rate > 84 else f"{retention_rate - 84:.1f}%"
            )
        
        with col3:
            employees_left = attrition_counts.get('Yes', 0)
            st.metric("Employees Left", employees_left)
        
        with col4:
            employees_retained = attrition_counts.get('No', 0)
            st.metric("Employees Retained", employees_retained)
        
        # Detailed findings
        st.markdown("####  Detailed Analysis")
        
        findings = self._analyze_detailed_patterns()
        
        for category, insights in findings.items():
            with st.expander(f" {category} Analysis"):
                for insight in insights:
                    st.markdown(f"• {insight}")
    
    def _analyze_detailed_patterns(self):
        """Analyze detailed patterns in the data"""
        findings = {}
        
        # Demographic Analysis
        demographic_insights = []
        
        # Age analysis
        if 'Age' in self.data.columns:
            age_attrition = self.data.groupby('Age')[self.target_column].apply(
                lambda x: (x == 'Yes').sum() / len(x) * 100
            ).sort_values(ascending=False)
            
            high_risk_ages = age_attrition[age_attrition > age_attrition.mean() + age_attrition.std()].index.tolist()
            if high_risk_ages:
                demographic_insights.append(f"Employees aged {min(high_risk_ages)}-{max(high_risk_ages)} show higher attrition rates")
        
        # Gender analysis
        if 'Gender' in self.data.columns:
            gender_attrition = pd.crosstab(self.data['Gender'], self.data[self.target_column], normalize='index') * 100
            if 'Yes' in gender_attrition.columns:
                gender_diff = gender_attrition['Yes'].max() - gender_attrition['Yes'].min()
                if gender_diff > 5:
                    demographic_insights.append(f"Gender shows significant difference in attrition rates ({gender_diff:.1f}% difference)")
        
        findings['Demographics'] = demographic_insights
        
        # Job-related Analysis
        job_insights = []
        
        # Department analysis
        if 'Department' in self.data.columns:
            dept_attrition = pd.crosstab(self.data['Department'], self.data[self.target_column], normalize='index') * 100
            if 'Yes' in dept_attrition.columns:
                highest_dept = dept_attrition['Yes'].idxmax()
                highest_rate = dept_attrition['Yes'].max()
                job_insights.append(f"{highest_dept} department has the highest attrition rate at {highest_rate:.1f}%")
        
        # Job role analysis
        if 'JobRole' in self.data.columns:
            role_attrition = pd.crosstab(self.data['JobRole'], self.data[self.target_column], normalize='index') * 100
            if 'Yes' in role_attrition.columns:
                high_risk_roles = role_attrition[role_attrition['Yes'] > role_attrition['Yes'].mean() + 5]['Yes']
                if len(high_risk_roles) > 0:
                    job_insights.append(f"High-risk job roles: {', '.join(high_risk_roles.index.tolist())}")
        
        # Overtime analysis
        if 'OverTime' in self.data.columns:
            overtime_attrition = pd.crosstab(self.data['OverTime'], self.data[self.target_column], normalize='index') * 100
            if 'Yes' in overtime_attrition.columns:
                overtime_effect = overtime_attrition.loc['Yes', 'Yes'] - overtime_attrition.loc['No', 'Yes']
                if overtime_effect > 10:
                    job_insights.append(f"Overtime work increases attrition risk by {overtime_effect:.1f}%")
        
        findings['Job Factors'] = job_insights
        
        # Satisfaction Analysis
        satisfaction_insights = []
        
        satisfaction_cols = [col for col in self.data.columns if 'Satisfaction' in col]
        for col in satisfaction_cols:
            if col in self.data.columns:
                low_satisfaction = self.data[self.data[col] <= 2]
                if len(low_satisfaction) > 0:
                    low_sat_attrition = (low_satisfaction[self.target_column] == 'Yes').sum() / len(low_satisfaction) * 100
                    avg_attrition = (self.data[self.target_column] == 'Yes').sum() / len(self.data) * 100
                    if low_sat_attrition > avg_attrition + 10:
                        satisfaction_insights.append(f"Low {col} significantly increases attrition risk ({low_sat_attrition:.1f}% vs {avg_attrition:.1f}% average)")
        
        findings['Satisfaction'] = satisfaction_insights
        
        # Compensation Analysis
        compensation_insights = []
        
        if 'MonthlyIncome' in self.data.columns:
            # Analyze income quartiles
            income_quartiles = pd.qcut(self.data['MonthlyIncome'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
            income_attrition = pd.crosstab(income_quartiles, self.data[self.target_column], normalize='index') * 100
            if 'Yes' in income_attrition.columns:
                lowest_quartile_attrition = income_attrition.loc['Q1', 'Yes']
                highest_quartile_attrition = income_attrition.loc['Q4', 'Yes']
                income_effect = lowest_quartile_attrition - highest_quartile_attrition
                if income_effect > 5:
                    compensation_insights.append(f"Lower income employees have {income_effect:.1f}% higher attrition rate")
        
        findings['Compensation'] = compensation_insights
        
        return findings
    
    def _analyze_risk_factors(self):
        """Analyze and display risk factors"""
        st.markdown("####  Attrition Risk Factors")
        
        # Calculate correlation with attrition
        numerical_data = self.data.select_dtypes(include=[np.number])
        
        # Encode target variable if it's categorical
        target_encoded = self.data[self.target_column]
        if target_encoded.dtype == 'object':
            target_encoded = (target_encoded == 'Yes').astype(int)
        
        # Calculate correlations
        correlations = {}
        for col in numerical_data.columns:
            if col != self.target_column:
                corr = numerical_data[col].corr(target_encoded)
                if not np.isnan(corr):
                    correlations[col] = abs(corr)
        
        # Sort by absolute correlation
        risk_factors = sorted(correlations.items(), key=lambda x: x[1], reverse=True)[:10]
        
        # Display risk factors
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("** Top Risk Factors (by correlation):**")
            risk_df = pd.DataFrame(risk_factors, columns=['Factor', 'Correlation'])
            st.dataframe(risk_df.round(3))
        
        with col2:
            # Risk factors visualization
            fig_risk = px.bar(
                x=[item[1] for item in risk_factors],
                y=[item[0] for item in risk_factors],
                orientation='h',
                title="Risk Factors by Correlation Strength",
                labels={'x': 'Absolute Correlation', 'y': 'Risk Factors'}
            )
            st.plotly_chart(fig_risk, use_container_width=True)
        
        # Risk factor categories
        st.markdown("####  Risk Factor Categories")
        
        self._categorize_risk_factors(risk_factors)
    
    def _categorize_risk_factors(self, risk_factors):
        """Categorize risk factors by type"""
        categories = {
            'Job Characteristics': [],
            'Compensation & Benefits': [],
            'Work Environment': [],
            'Personal Factors': [],
            'Career Development': []
        }
        
        for factor, correlation in risk_factors:
            factor_lower = factor.lower()
            
            if any(term in factor_lower for term in ['job', 'role', 'department', 'overtime', 'travel']):
                categories['Job Characteristics'].append((factor, correlation))
            elif any(term in factor_lower for term in ['income', 'salary', 'stock', 'rate']):
                categories['Compensation & Benefits'].append((factor, correlation))
            elif any(term in factor_lower for term in ['satisfaction', 'environment', 'balance']):
                categories['Work Environment'].append((factor, correlation))
            elif any(term in factor_lower for term in ['age', 'gender', 'marital', 'distance']):
                categories['Personal Factors'].append((factor, correlation))
            else:
                categories['Career Development'].append((factor, correlation))
        
        # Display categorized risk factors
        for category, factors in categories.items():
            if factors:
                with st.expander(f" {category}"):
                    for factor, corr in factors:
                        st.write(f"• **{factor}**: {corr:.3f} correlation")
    
    def _generate_recommendations(self):
        """Generate actionable business recommendations"""
        st.markdown("####  Strategic Recommendations")
        
        recommendations = {
            " Immediate Actions (0-3 months)": [
                "Conduct exit interviews with recent departures to identify specific pain points",
                "Review compensation packages, especially for high-risk employee segments",
                "Implement flexible work arrangements to improve work-life balance",
                "Address overtime policies and workload distribution",
                "Establish regular one-on-one meetings between managers and employees"
            ],
            
            " Medium-term Initiatives (3-12 months)": [
                "Develop comprehensive career development programs",
                "Implement mentorship and coaching programs",
                "Enhance employee recognition and reward systems",
                "Improve workplace environment and employee satisfaction",
                "Create internal mobility opportunities and job rotation programs",
                "Establish employee wellness and mental health support programs"
            ],
            
            " Long-term Strategy (12+ months)": [
                "Build a predictive analytics system for proactive attrition management",
                "Develop a comprehensive employer branding strategy",
                "Create a culture of continuous feedback and improvement",
                "Implement succession planning for critical roles",
                "Establish partnerships with educational institutions for talent pipeline",
                "Build an employee experience management platform"
            ],
            
            " HR Analytics & Monitoring": [
                "Set up regular attrition monitoring dashboards",
                "Implement employee Net Promoter Score (eNPS) tracking",
                "Create early warning systems for at-risk employees",
                "Establish benchmarking against industry standards",
                "Regular pulse surveys to monitor employee sentiment",
                "Track the effectiveness of retention initiatives"
            ]
        }
        
        for category, actions in recommendations.items():
            with st.expander(category):
                for action in actions:
                    st.markdown(f" {action}")
        
        # Priority matrix
        st.markdown("####  Priority Action Matrix")
        
        priority_data = {
            'Action': [
                'Address Overtime Issues',
                'Improve Job Satisfaction',
                'Review Compensation',
                'Enhance Work-Life Balance',
                'Career Development',
                'Manager Training',
                'Exit Interview Analysis',
                'Employee Recognition'
            ],
            'Impact': [9, 8, 7, 8, 6, 7, 5, 6],
            'Effort': [3, 6, 8, 5, 7, 6, 2, 4],
            'Priority': ['High', 'High', 'Medium', 'High', 'Medium', 'Medium', 'High', 'Medium']
        }
        
        priority_df = pd.DataFrame(priority_data)
        
        fig_priority = px.scatter(
            priority_df,
            x='Effort',
            y='Impact',
            size=[3]*len(priority_df),
            color='Priority',
            text='Action',
            title="Action Priority Matrix (Impact vs Effort)",
            color_discrete_map={'High': 'red', 'Medium': 'orange', 'Low': 'green'}
        )
        
        fig_priority.update_traces(textposition="top center")
        fig_priority.update_layout(height=500)
        st.plotly_chart(fig_priority, use_container_width=True)
    
    def _roi_analysis(self):
        """Analyze return on investment for retention initiatives"""
        st.markdown("####  ROI Analysis for Retention Initiatives")
        
        # Cost calculations
        st.markdown("#####  Cost of Employee Attrition")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Input parameters for ROI calculation
            avg_salary = st.number_input("Average Annual Salary ($)", value=50000, min_value=20000, max_value=200000)
            recruitment_cost_pct = st.slider("Recruitment Cost (% of salary)", value=20, min_value=10, max_value=50)
            training_cost_pct = st.slider("Training Cost (% of salary)", value=15, min_value=5, max_value=30)
            productivity_loss_pct = st.slider("Productivity Loss (% of salary)", value=25, min_value=10, max_value=50)
        
        with col2:
            # Calculate costs
            employees_left = (self.data[self.target_column] == 'Yes').sum()
            total_employees = len(self.data)
            
            recruitment_cost = avg_salary * (recruitment_cost_pct / 100)
            training_cost = avg_salary * (training_cost_pct / 100)
            productivity_loss = avg_salary * (productivity_loss_pct / 100)
            
            cost_per_departure = recruitment_cost + training_cost + productivity_loss
            total_attrition_cost = cost_per_departure * employees_left
            
            st.metric("Cost per Departure", f"${cost_per_departure:,.0f}")
            st.metric("Total Annual Attrition Cost", f"${total_attrition_cost:,.0f}")
            st.metric("Cost per Employee", f"${total_attrition_cost / total_employees:,.0f}")
        
        # ROI scenarios
        st.markdown("#####  ROI Scenarios for Retention Programs")
        
        scenarios = {
            'Conservative': {'reduction': 10, 'investment': 100000},
            'Moderate': {'reduction': 20, 'investment': 200000},
            'Aggressive': {'reduction': 35, 'investment': 350000}
        }
        
        roi_results = []
        
        for scenario, params in scenarios.items():
            reduction_pct = params['reduction']
            investment = params['investment']
            
            reduced_departures = employees_left * (reduction_pct / 100)
            savings = reduced_departures * cost_per_departure
            roi = ((savings - investment) / investment) * 100
            payback_months = (investment / (savings / 12)) if savings > 0 else float('inf')
            
            roi_results.append({
                'Scenario': scenario,
                'Investment': f"${investment:,}",
                'Attrition Reduction': f"{reduction_pct}%",
                'Annual Savings': f"${savings:,.0f}",
                'ROI': f"{roi:.1f}%",
                'Payback (months)': f"{payback_months:.1f}" if payback_months != float('inf') else "N/A"
            })
        
        roi_df = pd.DataFrame(roi_results)
        st.dataframe(roi_df)
        
        # ROI visualization
        fig_roi = go.Figure()
        
        for scenario in scenarios.keys():
            scenario_data = scenarios[scenario]
            investment = scenario_data['investment']
            reduction_pct = scenario_data['reduction']
            
            # Calculate cumulative savings over 3 years
            months = list(range(1, 37))
            monthly_savings = (employees_left * (reduction_pct / 100) * cost_per_departure) / 12
            cumulative_savings = [monthly_savings * month for month in months]
            net_benefit = [savings - investment for savings in cumulative_savings]
            
            fig_roi.add_trace(go.Scatter(
                x=months,
                y=net_benefit,
                mode='lines',
                name=f'{scenario} Scenario',
                line=dict(width=2)
            ))
        
        fig_roi.add_hline(y=0, line_dash="dash", line_color="red", annotation_text="Break-even")
        
        fig_roi.update_layout(
            title="ROI Timeline for Retention Programs (3 Years)",
            xaxis_title="Months",
            yaxis_title="Net Benefit ($)",
            height=400
        )
        
        st.plotly_chart(fig_roi, use_container_width=True)
        
        # Implementation timeline
        
        timeline_data = {
            'Phase': ['Analysis & Planning', 'Quick Wins', 'Core Programs', 'Advanced Analytics', 'Optimization'],
            'Duration (months)': [1, 2, 6, 4, 3],
            'Cost ($)': [25000, 50000, 150000, 75000, 50000],
            'Expected Impact': ['Foundation', 'Early Results', 'Major Impact', 'Predictive Power', 'Continuous Improvement']
        }
        
        timeline_df = pd.DataFrame(timeline_data)
        st.dataframe(timeline_df)
        
        # Success metrics
        
        metrics = [
            " **Attrition Rate**: Monthly and quarterly tracking",
            " **Cost per Hire**: Monitor recruitment efficiency",
            "⏱ **Time to Productivity**: New employee ramp-up time",
            " **Employee Satisfaction**: Regular pulse surveys",
            " **Internal Mobility Rate**: Career advancement tracking",
            " **Manager Effectiveness**: 360-degree feedback scores",
            " **Return on Investment**: Financial impact measurement",
            " **Early Warning Indicators**: Predictive model accuracy"
        ]
        
        for metric in metrics:
            st.markdown(metric)