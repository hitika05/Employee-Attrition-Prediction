import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

class EDAVisualizer:
    def __init__(self):
        self.data = None
        self.target_column = 'Attrition'
    
    def load_data(self, data):
        """Load and prepare data for visualization"""
        self.data = data.copy()
        # Convert problematic dtypes to standard types
        for col in self.data.columns:
            if str(self.data[col].dtype).startswith('int'):
                self.data[col] = self.data[col].astype(int)
            elif str(self.data[col].dtype).startswith('float'):
                self.data[col] = self.data[col].astype(float)
        return self.data
    
    def show_overview(self):
        """Display dashboard overview"""
        if self.data is None:
            st.error("Please upload data first")
            return
        
        st.markdown("### Analytics Overview")
        
        total_employees = len(self.data)
        if self.target_column in self.data.columns:
            attrition_count = len(self.data[self.data[self.target_column] == 'Yes'])
            retention_count = len(self.data[self.data[self.target_column] == 'No'])
            attrition_rate = (attrition_count / total_employees * 100)
        else:
            attrition_count = 0
            retention_count = total_employees
            attrition_rate = 0
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Employees", total_employees)
        
        with col2:
            st.metric("Employees Left", attrition_count)
        
        with col3:
            st.metric("Employees Retained", retention_count)
        
        with col4:
            st.metric("Attrition Rate", f"{attrition_rate:.1f}%")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            self._show_attrition_by_department()
        
        with col2:
            self._show_age_distribution()
        
        col1, col2 = st.columns(2)
        
        with col1:
            self._show_salary_analysis()
        
        with col2:
            self._show_experience_analysis()
    
    def _show_attrition_by_department(self):
        """Show attrition breakdown by department with insights"""
        if 'Department' in self.data.columns:
            st.markdown("#### Department")
            
            dept_attrition = pd.crosstab(self.data['Department'], self.data[self.target_column])
            if 'Yes' in dept_attrition.columns and 'No' in dept_attrition.columns:
                dept_attrition['Attrition_Rate'] = (dept_attrition['Yes'] / (dept_attrition['Yes'] + dept_attrition['No'])) * 100
            else:
                dept_attrition['Attrition_Rate'] = 0
            
            fig = px.bar(
                x=dept_attrition.index,
                y=dept_attrition['Attrition_Rate'],
                title="Attrition by Department",
                labels={'x': 'Department', 'y': 'Attrition Rate (%)'},
                color=dept_attrition['Attrition_Rate'],
                color_continuous_scale='Reds'
            )
            fig.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig, use_container_width=True)
            
            highest_dept = dept_attrition['Attrition_Rate'].idxmax()
            highest_rate = dept_attrition['Attrition_Rate'].max()
            lowest_dept = dept_attrition['Attrition_Rate'].idxmin()
            lowest_rate = dept_attrition['Attrition_Rate'].min()
            
            st.markdown(f"**Highest:** {highest_dept} - {highest_rate:.1f}%")
            st.markdown(f"**Lowest:** {lowest_dept} - {lowest_rate:.1f}%")
    
    def _show_age_distribution(self):
        """Show age distribution"""
        if 'Age' in self.data.columns:
            st.markdown("#### Age")
            fig = px.histogram(
                self.data, 
                x='Age',
                color=self.target_column,
                title="Age Distribution",
                nbins=15,
                barmode='overlay',
                opacity=0.7,
                color_discrete_map={'Yes': '#ff6b6b', 'No': '#4dabf7'}
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
            
            # Age-based insights
            if self.target_column in self.data.columns:
                age_groups = pd.cut(self.data['Age'], bins=[0, 25, 35, 45, 100], labels=['Under 25', '25-35', '35-45', '45+'])
                age_attrition = self.data.groupby(age_groups)[self.target_column].apply(lambda x: (x == 'Yes').mean() * 100)
                
                st.markdown("** Age Group Analysis:**")
                highest_risk_age = age_attrition.idxmax()
                highest_risk_rate = age_attrition.max()
                
                st.markdown(f" **Highest Risk**: {highest_risk_age} age group with **{highest_risk_rate:.1f}%** attrition")
                
                for age_group, rate in age_attrition.items():
                    if rate > 25:
                        risk_level = " High Risk"
                    elif rate > 15:
                        risk_level = "🟡 Medium Risk"
                    else:
                        risk_level = "🟢 Low Risk"
                    st.markdown(f"- **{age_group}**: {rate:.1f}% attrition {risk_level}")
                
                # Strategic insights
                avg_age_left = self.data[self.data[self.target_column] == 'Yes']['Age'].mean()
                avg_age_stayed = self.data[self.data[self.target_column] == 'No']['Age'].mean()
                
                st.markdown(f"Average age of departing employees: **{avg_age_left:.1f} years**")
                st.markdown(f"Average age of retained employees: **{avg_age_stayed:.1f} years**")
    
    def _show_salary_analysis(self):
        """Show salary analysis"""
        if 'MonthlyIncome' in self.data.columns:
            st.markdown("#### Compensation")
            fig = px.box(
                self.data,
                x=self.target_column,
                y='MonthlyIncome',
                title="Monthly Income",
                color=self.target_column,
                color_discrete_map={'Yes': '#ff6b6b', 'No': '#4dabf7'}
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
            
            if self.target_column in self.data.columns:
                avg_salary_left = self.data[self.data[self.target_column] == 'Yes']['MonthlyIncome'].mean()
                avg_salary_stayed = self.data[self.data[self.target_column] == 'No']['MonthlyIncome'].mean()
                
                st.markdown(f"**Left:** ${avg_salary_left:,.0f}/month")
                st.markdown(f"**Stayed:** ${avg_salary_stayed:,.0f}/month")
    
    def _show_experience_analysis(self):
        """Show experience analysis"""
        if 'YearsAtCompany' in self.data.columns:
            st.markdown("#### Tenure")
            if 'MonthlyIncome' in self.data.columns:
                fig = px.scatter(
                    self.data,
                    x='YearsAtCompany',
                    y='MonthlyIncome',
                    color=self.target_column,
                    title="Tenure vs Income",
                    color_discrete_map={'Yes': '#ff6b6b', 'No': '#4dabf7'},
                    opacity=0.7
                )
            else:
                fig = px.histogram(
                    self.data,
                    x='YearsAtCompany',
                    color=self.target_column,
                    title="Tenure Distribution",
                    color_discrete_map={'Yes': '#ff6b6b', 'No': '#4dabf7'}
                )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
            
            # Tenure insights
            if self.target_column in self.data.columns:
                avg_tenure_left = self.data[self.data[self.target_column] == 'Yes']['YearsAtCompany'].mean()
                avg_tenure_stayed = self.data[self.data[self.target_column] == 'No']['YearsAtCompany'].mean()
                
                st.markdown(f"**Left:** {avg_tenure_left:.1f} years")
                st.markdown(f"**Stayed:** {avg_tenure_stayed:.1f} years")
    
    def show_correlation_analysis(self):
        """Show correlation analysis for numerical features"""
        if self.data is None:
            return
        
        st.markdown("###  Feature Correlations")
        
        # Select only numeric columns
        numeric_columns = self.data.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 1:
            corr_matrix = self.data[numeric_columns].corr()
            
            fig = px.imshow(
                corr_matrix,
                title="Feature Correlation Heatmap",
                aspect="auto",
                color_continuous_scale='RdBu_r',
                zmin=-1, zmax=1
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough numeric features for correlation analysis")
    
    def show_detailed_insights(self):
        """Show comprehensive business insights and action plan"""
        if self.data is None:
            return
        
        st.markdown("###  Strategic Business Insights & Action Plan")
        
        insights = []
        recommendations = []
        
        # Calculate key insights
        if self.target_column in self.data.columns:
            attrition_rate = (len(self.data[self.data[self.target_column] == 'Yes']) / len(self.data) * 100)
            
            # Risk level assessment
            if attrition_rate > 30:
                risk_level = " CRITICAL"
                urgency = "IMMEDIATE ACTION REQUIRED"
                insights.append(f" **Crisis Mode**: {attrition_rate:.1f}% attrition rate threatens business continuity")
                recommendations.extend([
                    "Implement emergency retention bonuses for key personnel",
                    "Conduct immediate all-hands meeting to address concerns", 
                    "Accelerate hiring to replace departing talent",
                    "Review and adjust compensation packages within 30 days"
                ])
            elif attrition_rate > 20:
                risk_level = "🟡 HIGH"
                urgency = "STRATEGIC INTERVENTION NEEDED"
                insights.append(f" **Above Industry Standards**: {attrition_rate:.1f}% attrition requires strategic response")
                recommendations.extend([
                    "Launch comprehensive employee engagement survey",
                    "Develop targeted retention strategies by department",
                    "Implement stay interviews with key personnel",
                    "Review management training and leadership development"
                ])
            elif attrition_rate > 10:
                risk_level = "🟢 MODERATE"
                urgency = "PROACTIVE MANAGEMENT REQUIRED"
                insights.append(f" **Manageable Range**: {attrition_rate:.1f}% attrition is within acceptable bounds")
                recommendations.extend([
                    "Continue current retention strategies",
                    "Monitor trends and early warning indicators",
                    "Focus on high-risk employee segments",
                    "Share best practices across departments"
                ])
            else:
                urgency = "MAINTAIN CURRENT EXCELLENCE"
                insights.append(f" **Industry Leading**: {attrition_rate:.1f}% attrition demonstrates exceptional retention")
                recommendations.extend([
                    "Document and share successful retention practices",
                    "Develop mentorship programs to maintain culture",
                    "Consider becoming a case study for other organizations",
                    "Focus on continuous improvement and innovation"
                ])
        
        # Department insights
        if 'Department' in self.data.columns:
            dept_attrition = pd.crosstab(self.data['Department'], self.data[self.target_column])
            if 'Yes' in dept_attrition.columns:
                dept_rates = (dept_attrition['Yes'] / dept_attrition.sum(axis=1) * 100).sort_values(ascending=False)
                highest_dept = dept_rates.index[0]
                highest_rate = dept_rates.iloc[0]
                lowest_dept = dept_rates.index[-1]
                lowest_rate = dept_rates.iloc[-1]
                
                insights.append(f" **Departmental Variance**: {highest_dept} ({highest_rate:.1f}%) vs {lowest_dept} ({lowest_rate:.1f}%)")
                
                if highest_rate - lowest_rate > 15:
                    recommendations.extend([
                        f"Investigate management practices in {highest_dept} department",
                        f"Implement best practices from {lowest_dept} across organization",
                        "Standardize onboarding and management training",
                        "Address department-specific compensation gaps"
                    ])
        
        # Age insights
        if 'Age' in self.data.columns and self.target_column in self.data.columns:
            young_employees = self.data[self.data['Age'] < 30]
            if len(young_employees) > 0:
                young_attrition = (young_employees[self.target_column] == 'Yes').mean() * 100
                insights.append(f" **Young Talent**: {young_attrition:.1f}% of employees under 30 are leaving")
                
                if young_attrition > 25:
                    recommendations.extend([
                        "Develop comprehensive early-career development programs",
                        "Implement mentorship pairing with senior employees",
                        "Create clear career progression pathways",
                        "Offer student loan assistance and financial wellness programs"
                    ])
        
        # Compensation insights
        if 'MonthlyIncome' in self.data.columns and self.target_column in self.data.columns:
            avg_salary_left = self.data[self.data[self.target_column] == 'Yes']['MonthlyIncome'].mean()
            avg_salary_stayed = self.data[self.data[self.target_column] == 'No']['MonthlyIncome'].mean()
            salary_gap = avg_salary_stayed - avg_salary_left
            
            insights.append(f" **Compensation Gap**: Departing employees earned ${salary_gap:,.0f} less per month")
            
            if salary_gap > 1000:
                recommendations.extend([
                    "Conduct immediate market salary benchmarking",
                    "Implement pay equity analysis and adjustments",
                    "Review and update compensation philosophy",
                    "Consider performance-based bonus structures"
                ])
        
        # Display insights
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("####  Key Findings")
            st.markdown(f"**Risk Level**: {risk_level}")
            st.markdown(f"**Priority**: {urgency}")
            st.markdown("---")
            
            for insight in insights:
                st.markdown(f"• {insight}")
            
            # Cost impact
            if self.target_column in self.data.columns:
                departing_employees = len(self.data[self.data[self.target_column] == 'Yes'])
                estimated_cost = departing_employees * 75000  # Rough estimate of replacement cost
                st.markdown("---")
                st.markdown("####  Financial Impact")
                st.markdown(f"• **Employees Lost**: {departing_employees}")
                st.markdown(f"• **Estimated Replacement Cost**: ${estimated_cost:,}")
                st.markdown("• **Cost Includes**: Recruitment, training, productivity loss")
        
        with col2:
            st.markdown("####  Action Plan")
            st.markdown("**Immediate Actions (Next 30 Days):**")
            
            priority_actions = recommendations[:4] if recommendations else ["Continue monitoring employee satisfaction"]
            for i, action in enumerate(priority_actions, 1):
                st.markdown(f"{i}. {action}")
            
            st.markdown("---")
            st.markdown("**Long-term Strategy (3-6 Months):**")
            long_term_actions = [
                "Develop predictive attrition modeling",
                "Implement regular pulse surveys",
                "Create employee career development portal",
                "Establish cross-departmental best practice sharing",
                "Build manager effectiveness measurement system"
            ]
            
            for i, action in enumerate(long_term_actions, 1):
                st.markdown(f"{i}. {action}")
            
            st.markdown("---")
            st.markdown("####  Success Metrics")
            st.markdown("• Monthly attrition rate tracking")
            st.markdown("• Employee satisfaction scores")
            st.markdown("• Time-to-fill for open positions")
            st.markdown("• Cost per hire trends")
            st.markdown("• Manager effectiveness ratings")
        
        # ROI calculation
        st.markdown("---")
        st.markdown("####  Return on Investment")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Potential Annual Savings", f"${estimated_cost * 0.3:,.0f}", help="30% reduction in turnover")
        with col2:
            st.metric("Investment Required", f"${estimated_cost * 0.1:,.0f}", help="10% of replacement costs")
        with col3:
            roi = ((estimated_cost * 0.3) - (estimated_cost * 0.1)) / (estimated_cost * 0.1) * 100
            st.metric("ROI", f"{roi:.0f}%", help="Return on retention investment")
        
        if not insights:
            st.info(" Upload employee data to see detailed business insights and recommendations")