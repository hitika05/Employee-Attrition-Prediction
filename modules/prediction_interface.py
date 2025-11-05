"""
Prediction Interface Module for AttriSense
Provides user interface for making attrition predictions on new employee data.
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

class PredictionInterface:
    """Class to handle prediction interface and user input"""
    
    def __init__(self, ml_models):
        self.ml_models = ml_models
        self.target_column = 'Attrition'
        
    def show_prediction_form(self):
        """Display the prediction form and handle predictions"""
        st.markdown("###  Employee Attrition Prediction")
        
        # Get best model
        best_model_name, best_model = self.ml_models.get_best_model()
        
        if best_model is None:
            st.warning(" No trained models available. Please train models first.")
            return
        
        st.success(f" Using best model: **{best_model_name}**")
        
        # Model selection option
        available_models = list(self.ml_models.results.keys())
        selected_model_name = st.selectbox(
            "Select model for prediction:",
            available_models,
            index=available_models.index(best_model_name) if best_model_name in available_models else 0
        )
        
        selected_model = self.ml_models.results[selected_model_name]['model']
        
        # Prediction tabs
        tab1, tab2, tab3 = st.tabs([" Single Prediction", " Batch Prediction", " Random Employee"])
        
        with tab1:
            self._single_prediction_form(selected_model, selected_model_name)
        
        with tab2:
            self._batch_prediction_form(selected_model, selected_model_name)
        
        with tab3:
            self._random_prediction_demo(selected_model, selected_model_name)
    
    def _single_prediction_form(self, model, model_name):
        """Create form for single employee prediction"""
        st.markdown("####  Single Employee Prediction")
        
        # Create input form based on feature names
        feature_names = self.ml_models.feature_names
        
        # Organize features into categories for better UX
        personal_features = []
        job_features = []
        satisfaction_features = []
        other_features = []
        
        for feature in feature_names:
            feature_lower = feature.lower()
            if any(term in feature_lower for term in ['age', 'gender', 'marital', 'distance']):
                personal_features.append(feature)
            elif any(term in feature_lower for term in ['job', 'department', 'role', 'level', 'overtime']):
                job_features.append(feature)
            elif any(term in feature_lower for term in ['satisfaction', 'balance', 'environment']):
                satisfaction_features.append(feature)
            else:
                other_features.append(feature)
        
        # Create input form with sections
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            input_data = {}
            
            with col1:
                st.markdown("** Personal Information**")
                for feature in personal_features:
                    input_data[feature] = self._create_input_field(feature)
                
                st.markdown("** Job Information**")
                for feature in job_features:
                    input_data[feature] = self._create_input_field(feature)
            
            with col2:
                st.markdown("** Satisfaction & Work-Life**")
                for feature in satisfaction_features:
                    input_data[feature] = self._create_input_field(feature)
                
                st.markdown("** Other Factors**")
                for feature in other_features:
                    input_data[feature] = self._create_input_field(feature)
            
            # Submit button
            submitted = st.form_submit_button(" Predict Attrition", type="primary")
            
            if submitted:
                self._make_prediction(model, model_name, input_data)
    
    def _create_input_field(self, feature):
        """Create appropriate input field for each feature"""
        feature_lower = feature.lower()
        
        # Numerical fields with typical ranges
        if any(term in feature_lower for term in ['age']):
            return st.number_input(f"{feature}", min_value=18, max_value=70, value=30, key=f"input_{feature}")
        
        elif any(term in feature_lower for term in ['income', 'salary', 'rate']):
            return st.number_input(f"{feature}", min_value=0, max_value=100000, value=5000, key=f"input_{feature}")
        
        elif any(term in feature_lower for term in ['years', 'time']):
            return st.number_input(f"{feature}", min_value=0, max_value=50, value=5, key=f"input_{feature}")
        
        elif any(term in feature_lower for term in ['satisfaction', 'involvement', 'balance']):
            return st.selectbox(f"{feature}", [1, 2, 3, 4], index=2, key=f"input_{feature}")
        
        elif any(term in feature_lower for term in ['education']):
            return st.selectbox(f"{feature}", [1, 2, 3, 4, 5], index=2, key=f"input_{feature}")
        
        elif any(term in feature_lower for term in ['gender']):
            return st.selectbox(f"{feature}", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male", key=f"input_{feature}")
        
        elif any(term in feature_lower for term in ['overtime']):
            return st.selectbox(f"{feature}", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", key=f"input_{feature}")
        
        elif any(term in feature_lower for term in ['travel']):
            return st.selectbox(f"{feature}", [0, 1, 2], format_func=lambda x: ["Rarely", "Frequently", "No Travel"][x], key=f"input_{feature}")
        
        elif any(term in feature_lower for term in ['marital']):
            return st.selectbox(f"{feature}", [0, 1, 2], format_func=lambda x: ["Single", "Married", "Divorced"][x], key=f"input_{feature}")
        
        elif any(term in feature_lower for term in ['department']):
            return st.selectbox(f"{feature}", [0, 1, 2], format_func=lambda x: ["HR", "R&D", "Sales"][x], key=f"input_{feature}")
        
        else:
            # Default to number input
            return st.number_input(f"{feature}", value=0, key=f"input_{feature}")
    
    def _make_prediction(self, model, model_name, input_data):
        """Make prediction and display results"""
        try:
            # Prepare features for prediction
            features_array = np.array([input_data[feature] for feature in self.ml_models.feature_names])
            
            # Make prediction
            prediction, confidence = self.ml_models.predict_single(model, features_array)
            
            if prediction is not None:
                # Display prediction result
                st.markdown("---")
                st.markdown("###  Prediction Results")
                
                col1, col2, col3 = st.columns(3)
                
                # Determine prediction label
                if hasattr(self.ml_models, 'target_encoder'):
                    prediction_label = self.ml_models.target_encoder.inverse_transform([prediction])[0]
                else:
                    prediction_label = "Yes" if prediction == 1 else "No"
                
                with col1:
                    if prediction_label == "Yes":
                        st.error(f" **LIKELY TO LEAVE**")
                    else:
                        st.success(f" **LIKELY TO STAY**")
                
                with col2:
                    st.metric("Prediction", prediction_label)
                
                with col3:
                    if confidence is not None:
                        st.metric("Confidence", f"{confidence:.1%}")
                
                # Visualization of prediction
                if confidence is not None:
                    self._create_prediction_visualization(prediction_label, confidence)
                
                # Risk assessment and recommendations
                self._show_risk_assessment(prediction_label, confidence, input_data)
                
        except Exception as e:
            st.error(f" Error making prediction: {str(e)}")
    
    def _create_prediction_visualization(self, prediction_label, confidence):
        """Create visualization for prediction result"""
        # Gauge chart for confidence
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = confidence * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Prediction Confidence"},
            delta = {'reference': 50},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkred" if prediction_label == "Yes" else "darkgreen"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 80], 'color': "yellow"},
                    {'range': [80, 100], 'color': "red" if prediction_label == "Yes" else "green"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    def _show_risk_assessment(self, prediction_label, confidence, input_data):
        """Show risk assessment and recommendations"""
        st.markdown("###  Risk Assessment & Recommendations")
        
        if prediction_label == "Yes":
            # High risk employee
            st.error(" **HIGH ATTRITION RISK**")
            
            recommendations = [
                " Review compensation and benefits package",
                " Conduct exit interview to understand concerns",
                " Provide additional training and development opportunities",
                " Improve manager-employee relationship",
                " Assess work-life balance and workload",
                " Consider promotion or role enhancement opportunities"
            ]
            
            st.markdown("**Immediate Actions:**")
            for rec in recommendations:
                st.markdown(f"• {rec}")
        
        else:
            # Low risk employee
            st.success(" **LOW ATTRITION RISK**")
            
            retention_strategies = [
                " Recognize and reward good performance",
                " Continue providing growth opportunities",
                " Maintain open communication channels",
                " Set clear career development goals",
                " Consider them for leadership roles",
                " Use as mentor for new employees"
            ]
            
            st.markdown("**Retention Strategies:**")
            for strategy in retention_strategies:
                st.markdown(f"• {strategy}")
        
        # Risk factors analysis
        st.markdown("####  Key Risk Factors")
        
        risk_factors = self._identify_risk_factors(input_data)
        if risk_factors:
            for factor, description in risk_factors.items():
                st.warning(f" **{factor}**: {description}")
    
    def _identify_risk_factors(self, input_data):
        """Identify potential risk factors from input data"""
        risk_factors = {}
        
        # Check various risk indicators
        for feature, value in input_data.items():
            feature_lower = feature.lower()
            
            if 'overtime' in feature_lower and value == 1:
                risk_factors['Overtime Work'] = "Employee works overtime regularly"
            
            elif 'satisfaction' in feature_lower and value <= 2:
                risk_factors[f'Low {feature}'] = f"Below average satisfaction level ({value}/4)"
            
            elif 'balance' in feature_lower and value <= 2:
                risk_factors['Work-Life Balance'] = f"Poor work-life balance ({value}/4)"
            
            elif 'distance' in feature_lower and value > 20:
                risk_factors['Long Commute'] = f"Long distance from home ({value} units)"
            
            elif 'income' in feature_lower and value < 3000:
                risk_factors['Low Income'] = f"Below average monthly income (${value})"
        
        return risk_factors
    
    def _batch_prediction_form(self, model, model_name):
        """Create form for batch predictions"""
        st.markdown("####  Batch Prediction")
        
        st.info("Upload a CSV file with employee data to get predictions for multiple employees")
        
        uploaded_file = st.file_uploader(
            "Choose CSV file for batch prediction",
            type=['csv'],
            help="File should contain the same features as the training data"
        )
        
        if uploaded_file is not None:
            try:
                # Load the data
                batch_data = pd.read_csv(uploaded_file)
                st.success(f" Loaded {len(batch_data)} employees for prediction")
                
                # Show data preview
                st.markdown("**Data Preview:**")
                st.dataframe(batch_data.head())
                
                # Check if required features are present
                missing_features = [f for f in self.ml_models.feature_names if f not in batch_data.columns]
                
                if missing_features:
                    st.error(f" Missing required features: {missing_features}")
                    return
                
                if st.button(" Generate Batch Predictions"):
                    with st.spinner("Making predictions..."):
                        # Prepare data for prediction
                        X_batch = batch_data[self.ml_models.feature_names]
                        
                        # Make predictions
                        predictions = model.predict(X_batch)
                        
                        if hasattr(model, 'predict_proba'):
                            probabilities = model.predict_proba(X_batch)
                            confidences = np.max(probabilities, axis=1)
                        else:
                            confidences = None
                        
                        # Convert predictions to labels
                        if hasattr(self.ml_models, 'target_encoder'):
                            prediction_labels = self.ml_models.target_encoder.inverse_transform(predictions)
                        else:
                            prediction_labels = ["Yes" if p == 1 else "No" for p in predictions]
                        
                        # Add predictions to dataframe
                        results_df = batch_data.copy()
                        results_df['Predicted_Attrition'] = prediction_labels
                        if confidences is not None:
                            results_df['Confidence'] = confidences
                        
                        # Display results
                        st.markdown("###  Batch Prediction Results")
                        
                        # Summary statistics
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            total_employees = len(results_df)
                            st.metric("Total Employees", total_employees)
                        
                        with col2:
                            likely_to_leave = sum(results_df['Predicted_Attrition'] == 'Yes')
                            st.metric("Likely to Leave", likely_to_leave)
                        
                        with col3:
                            attrition_rate = (likely_to_leave / total_employees) * 100
                            st.metric("Predicted Attrition Rate", f"{attrition_rate:.1f}%")
                        
                        # Results visualization
                        fig_results = px.pie(
                            values=results_df['Predicted_Attrition'].value_counts().values,
                            names=results_df['Predicted_Attrition'].value_counts().index,
                            title="Batch Prediction Results"
                        )
                        st.plotly_chart(fig_results, use_container_width=True)
                        
                        # Download results
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label=" Download Results as CSV",
                            data=csv,
                            file_name="attrition_predictions.csv",
                            mime="text/csv"
                        )
                        
                        # Show detailed results
                        if st.checkbox("Show Detailed Results"):
                            st.dataframe(results_df)
                        
            except Exception as e:
                st.error(f" Error processing batch predictions: {str(e)}")
    
    def _random_prediction_demo(self, model, model_name):
        """Create random employee prediction demo"""
        st.markdown("####  Random Employee Demo")
        
        st.info("Generate a random employee profile and see the attrition prediction")
        
        if st.button(" Generate Random Employee"):
            # Generate random employee data
            random_data = self._generate_random_employee()
            
            # Display the generated employee
            st.markdown("**Generated Employee Profile:**")
            
            col1, col2 = st.columns(2)
            
            with col1:
                for i, (feature, value) in enumerate(random_data.items()):
                    if i < len(random_data) // 2:
                        st.write(f"**{feature}**: {value}")
            
            with col2:
                for i, (feature, value) in enumerate(random_data.items()):
                    if i >= len(random_data) // 2:
                        st.write(f"**{feature}**: {value}")
            
            # Make prediction
            self._make_prediction(model, model_name, random_data)
    
    def _generate_random_employee(self):
        """Generate random employee data for demo"""
        random_data = {}
        
        for feature in self.ml_models.feature_names:
            feature_lower = feature.lower()
            
            if 'age' in feature_lower:
                random_data[feature] = np.random.randint(22, 65)
            elif 'income' in feature_lower:
                random_data[feature] = np.random.randint(2000, 20000)
            elif 'years' in feature_lower:
                random_data[feature] = np.random.randint(0, 30)
            elif 'satisfaction' in feature_lower or 'involvement' in feature_lower or 'balance' in feature_lower:
                random_data[feature] = np.random.randint(1, 5)
            elif 'education' in feature_lower:
                random_data[feature] = np.random.randint(1, 6)
            elif 'distance' in feature_lower:
                random_data[feature] = np.random.randint(1, 30)
            elif 'overtime' in feature_lower or 'gender' in feature_lower:
                random_data[feature] = np.random.randint(0, 2)
            elif 'travel' in feature_lower:
                random_data[feature] = np.random.randint(0, 3)
            elif 'marital' in feature_lower or 'department' in feature_lower:
                random_data[feature] = np.random.randint(0, 3)
            else:
                random_data[feature] = np.random.randint(0, 10)
        
        return random_data