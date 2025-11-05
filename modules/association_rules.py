import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import warnings
warnings.filterwarnings('ignore')

class AssociationRuleMining:
    def __init__(self):
        self.data = None
        self.transactions = None
        self.frequent_itemsets = None
        self.rules = None
        
    def load_data(self, data):
        """Load and prepare data for association rule mining"""
        self.data = data.copy()
        return self.data
    
    def perform_association_analysis(self):
        """Perform association rule mining analysis"""
        if self.data is None:
            st.error("Please upload data first")
            return
        
        st.markdown("### Association Rules")
        
        self._prepare_transactions()
        
        if self.transactions is not None:
            col1, col2 = st.columns(2)
            
            with col1:
                min_support = st.slider("Minimum Support", 0.05, 0.3, 0.1, 0.05)
                
            with col2:
                min_confidence = st.slider("Minimum Confidence", 0.5, 0.95, 0.7, 0.05)
            
            self._find_association_rules(min_support, min_confidence)
            
            if self.rules is not None and len(self.rules) > 0:
                tab1, tab2 = st.tabs(["Rules", "Insights"])
                
                with tab1:
                    self._show_top_rules()
                    
                with tab2:
                    self._show_business_insights()
            else:
                st.warning("No strong association rules found with current parameters. Try lowering the support or confidence thresholds.")
    
    def _prepare_transactions(self):
        """Convert employee data to transaction format for association rule mining"""
        st.markdown("####  Preparing Employee Pattern Analysis...")
        
        # Create binary features for association rule mining
        transactions_list = []
        
        for _, row in self.data.iterrows():
            transaction = []
            
            # Age categories
            if 'Age' in row:
                if row['Age'] < 30:
                    transaction.append('Young_Employee')
                elif row['Age'] > 50:
                    transaction.append('Senior_Employee')
                else:
                    transaction.append('Mid_Career')
            
            # Income categories
            if 'MonthlyIncome' in row:
                if row['MonthlyIncome'] < 3000:
                    transaction.append('Low_Income')
                elif row['MonthlyIncome'] > 8000:
                    transaction.append('High_Income')
                else:
                    transaction.append('Medium_Income')
            
            # Job satisfaction
            if 'JobSatisfaction' in row:
                if row['JobSatisfaction'] <= 2:
                    transaction.append('Low_Job_Satisfaction')
                elif row['JobSatisfaction'] >= 4:
                    transaction.append('High_Job_Satisfaction')
            
            # Work-life balance
            if 'WorkLifeBalance' in row:
                if row['WorkLifeBalance'] <= 2:
                    transaction.append('Poor_Work_Life_Balance')
                elif row['WorkLifeBalance'] >= 4:
                    transaction.append('Good_Work_Life_Balance')
            
            # Overtime
            if 'OverTime' in row and row['OverTime'] == 'Yes':
                transaction.append('Works_Overtime')
            
            # Distance from home
            if 'DistanceFromHome' in row:
                if row['DistanceFromHome'] > 20:
                    transaction.append('Long_Commute')
                elif row['DistanceFromHome'] < 5:
                    transaction.append('Short_Commute')
            
            # Job level
            if 'JobLevel' in row:
                if row['JobLevel'] <= 2:
                    transaction.append('Entry_Level')
                elif row['JobLevel'] >= 4:
                    transaction.append('Senior_Level')
            
            # Years at company
            if 'YearsAtCompany' in row:
                if row['YearsAtCompany'] < 2:
                    transaction.append('New_Employee')
                elif row['YearsAtCompany'] > 10:
                    transaction.append('Veteran_Employee')
            
            # Years since promotion
            if 'YearsSinceLastPromotion' in row:
                if row['YearsSinceLastPromotion'] > 5:
                    transaction.append('Promotion_Overdue')
                elif row['YearsSinceLastPromotion'] == 0:
                    transaction.append('Recently_Promoted')
            
            # Performance rating
            if 'PerformanceRating' in row:
                if row['PerformanceRating'] <= 3:
                    transaction.append('Below_Average_Performance')
                else:
                    transaction.append('Above_Average_Performance')
            
            # Environment satisfaction
            if 'EnvironmentSatisfaction' in row:
                if row['EnvironmentSatisfaction'] <= 2:
                    transaction.append('Poor_Environment_Satisfaction')
            
            # Department
            if 'Department' in row:
                dept_clean = row['Department'].replace(' ', '_').replace('&', 'and')
                transaction.append(f'Dept_{dept_clean}')
            
            # Attrition (target)
            if 'Attrition' in row:
                if row['Attrition'] == 'Yes':
                    transaction.append('LEFT_COMPANY')
                else:
                    transaction.append('STAYED_COMPANY')
            
            transactions_list.append(transaction)
        
        # Convert to binary matrix
        te = TransactionEncoder()
        te_ary = te.fit(transactions_list).transform(transactions_list)
        self.transactions = pd.DataFrame(te_ary, columns=te.columns_)
        
        st.success(f" Prepared {len(self.transactions)} employee profiles with {len(te.columns_)} features")
        
        # Show feature distribution
        with st.expander(" Feature Distribution", expanded=False):
            feature_counts = self.transactions.sum().sort_values(ascending=False)
            fig = px.bar(
                x=feature_counts.values[:15], 
                y=feature_counts.index[:15],
                orientation='h',
                title="Top 15 Most Common Employee Characteristics",
                labels={'x': 'Number of Employees', 'y': 'Characteristic'}
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
    
    def _find_association_rules(self, min_support, min_confidence):
        """Find frequent itemsets and generate association rules"""
        try:
            # Find frequent itemsets
            frequent_itemsets = apriori(
                self.transactions, 
                min_support=min_support, 
                use_colnames=True
            )
            
            if len(frequent_itemsets) == 0:
                st.warning("No frequent patterns found. Try lowering the minimum support.")
                return
            
            # Generate association rules
            rules = association_rules(
                frequent_itemsets, 
                metric="confidence", 
                min_threshold=min_confidence
            )
            
            if len(rules) == 0:
                st.warning("No strong rules found. Try lowering the minimum confidence.")
                return
            
            # Filter for rules involving attrition
            attrition_rules = rules[
                rules['consequents'].astype(str).str.contains('LEFT_COMPANY|STAYED_COMPANY')
            ].copy()
            
            if len(attrition_rules) > 0:
                self.rules = attrition_rules.sort_values('confidence', ascending=False)
                self.frequent_itemsets = frequent_itemsets
                st.success(f" Found {len(self.rules)} association rules related to employee attrition")
            else:
                st.warning("No rules found specifically related to attrition. Try adjusting parameters.")
                
        except Exception as e:
            st.error(f"Error in association rule mining: {e}")
    
    def _show_top_rules(self):
        """Display top association rules"""
        st.markdown("#### Association Rules")
        
        rules_display = self.rules.copy()
        rules_display['antecedents_str'] = rules_display['antecedents'].apply(
            lambda x: ' + '.join(sorted(list(x)))
        )
        rules_display['consequents_str'] = rules_display['consequents'].apply(
            lambda x: ' + '.join(sorted(list(x)))
        )
        
        top_rules = rules_display.head(10)
        
        for i, (_, rule) in enumerate(top_rules.iterrows(), 1):
            if 'LEFT_COMPANY' in rule['consequents_str']:
                card_color = "#ffebee"
                border_color = "#f44336"
            else:
                card_color = "#e8f5e8"
                border_color = "#4caf50"
            
            st.markdown(f"""
            <div style="
                border: 2px solid {border_color}; 
                border-radius: 10px; 
                padding: 15px; 
                margin: 10px 0;
                background-color: {card_color};
            ">
                <h4 style="color: {border_color}; margin-top: 0;">Rule #{i}</h4>
                <p style="font-size: 16px; margin: 10px 0;">
                    <strong>IF:</strong> {rule['antecedents_str'].replace('_', ' ')}
                    <br>
                    <strong>THEN:</strong> {rule['consequents_str'].replace('_', ' ')}
                </p>
                <div style="display: flex; justify-content: space-between; margin-top: 15px;">
                    <span><strong>Confidence:</strong> {rule['confidence']:.1%}</span>
                    <span><strong>Support:</strong> {rule['support']:.1%}</span>
                    <span><strong>Lift:</strong> {rule['lift']:.2f}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    def _visualize_rules(self):
        """Create visualizations for association rules"""
        st.markdown("####  Rule Visualization")
        
        # Scatter plot of rules
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Support vs Confidence', 'Confidence vs Lift', 
                          'Support vs Lift', 'Rule Strength Distribution'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"type": "histogram"}]]
        )
        
        # Support vs Confidence
        fig.add_trace(
            go.Scatter(
                x=self.rules['support'],
                y=self.rules['confidence'],
                mode='markers',
                marker=dict(
                    size=self.rules['lift'] * 5,
                    color=self.rules['lift'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Lift")
                ),
                text=[f"Lift: {lift:.2f}" for lift in self.rules['lift']],
                name='Rules'
            ),
            row=1, col=1
        )
        
        # Confidence vs Lift
        fig.add_trace(
            go.Scatter(
                x=self.rules['confidence'],
                y=self.rules['lift'],
                mode='markers',
                marker=dict(color='blue', size=8),
                name='Rules'
            ),
            row=1, col=2
        )
        
        # Support vs Lift
        fig.add_trace(
            go.Scatter(
                x=self.rules['support'],
                y=self.rules['lift'],
                mode='markers',
                marker=dict(color='green', size=8),
                name='Rules'
            ),
            row=2, col=1
        )
        
        # Lift distribution
        fig.add_trace(
            go.Histogram(
                x=self.rules['lift'],
                nbinsx=20,
                name='Lift Distribution'
            ),
            row=2, col=2
        )
        
        fig.update_layout(height=800, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    def _show_risk_patterns(self):
        """Show specific patterns related to attrition risk"""
        st.markdown("####  High-Risk Employee Patterns")
        
        # Filter for leaving patterns
        leaving_rules = self.rules[
            self.rules['consequents'].astype(str).str.contains('LEFT_COMPANY')
        ].copy()
        
        if len(leaving_rules) > 0:
            st.markdown("** Combinations that lead to employee departure:**")
            
            for i, (_, rule) in enumerate(leaving_rules.head(5).iterrows(), 1):
                antecedents = ' + '.join(sorted(list(rule['antecedents'])))
                
                # Calculate impact
                affected_employees = int(rule['support'] * len(self.data))
                
                st.markdown(f"""
                **Risk Pattern #{i}:**
                - **Profile**: {antecedents.replace('_', ' ')}
                - **Risk**: {rule['confidence']:.1%} chance of leaving
                - **Affected Employees**: ~{affected_employees} employees
                - **Strength**: {rule['lift']:.1f}x higher than average
                """)
        
        # Filter for staying patterns
        staying_rules = self.rules[
            self.rules['consequents'].astype(str).str.contains('STAYED_COMPANY')
        ].copy()
        
        if len(staying_rules) > 0:
            st.markdown("---")
            st.markdown("** Combinations that lead to employee retention:**")
            
            for i, (_, rule) in enumerate(staying_rules.head(3).iterrows(), 1):
                antecedents = ' + '.join(sorted(list(rule['antecedents'])))
                
                st.markdown(f"""
                **Retention Pattern #{i}:**
                - **Profile**: {antecedents.replace('_', ' ')}
                - **Retention**: {rule['confidence']:.1%} chance of staying
                - **Success Factor**: {rule['lift']:.1f}x better retention
                """)
    
    def _show_business_insights(self):
        """Generate business insights from association rules"""
        st.markdown("#### Key Insights")
        
        leaving_rules = self.rules[
            self.rules['consequents'].astype(str).str.contains('LEFT_COMPANY')
        ]
        
        if len(leaving_rules) > 0:
            top_risk_rule = leaving_rules.iloc[0]
            risk_factors = list(top_risk_rule['antecedents'])
            
            st.markdown(f"**Top Risk**: {' + '.join(risk_factors).replace('_', ' ')} → {top_risk_rule['confidence']:.1%} attrition rate")
        
        staying_rules = self.rules[
            self.rules['consequents'].astype(str).str.contains('STAYED_COMPANY')
        ]
        
        if len(staying_rules) > 0:
            top_retention_rule = staying_rules.iloc[0]
            retention_factors = list(top_retention_rule['antecedents'])
            
            st.markdown(f"**Top Retention**: {' + '.join(retention_factors).replace('_', ' ')} → {top_retention_rule['confidence']:.1%} retention rate")