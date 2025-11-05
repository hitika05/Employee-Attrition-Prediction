"""
Machine Learning Models Module for AttriSense
Implements and evaluates classification models for employee attrition prediction.
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class MLModels:
    """Class to handle machine learning model training and evaluation"""
    
    def __init__(self, data):
        self.data = data
        self.target_column = 'Attrition'
        self.models = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.results = {}
        
    def prepare_data(self):
        """Prepare data for model training"""
        if self.target_column not in self.data.columns:
            st.error(f"Target column '{self.target_column}' not found in dataset")
            return False
        
        # Separate features and target
        X = self.data.drop(columns=[self.target_column])
        y = self.data[self.target_column]
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Encode target if it's categorical
        if y.dtype == 'object':
            le = LabelEncoder()
            y = le.fit_transform(y)
            self.target_encoder = le
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        st.success(f" Data prepared: {len(self.X_train)} training samples, {len(self.X_test)} test samples")
        return True
    
    def initialize_models(self):
        """Initialize machine learning models"""
        self.models = {
            'Decision Tree': DecisionTreeClassifier(
                random_state=42,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5
            ),
            'Naive Bayes': GaussianNB(),
            'Logistic Regression': LogisticRegression(
                random_state=42,
                max_iter=1000
            ),
            'Random Forest': RandomForestClassifier(
                random_state=42,
                n_estimators=100,
                max_depth=10
            )
        }
        
        st.info(f" Initialized {len(self.models)} models: {', '.join(self.models.keys())}")
    
    def train_and_evaluate_models(self):
        """Train and evaluate all models"""
        if not self.prepare_data():
            return None
        
        self.initialize_models()
        results = {}
        
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, (name, model) in enumerate(self.models.items()):
            status_text.text(f"Training {name}...")
            
            try:
                # Train the model
                model.fit(self.X_train, self.y_train)
                
                # Make predictions
                y_pred = model.predict(self.X_test)
                y_pred_proba = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else None
                
                # Calculate metrics
                accuracy = accuracy_score(self.y_test, y_pred)
                precision = precision_score(self.y_test, y_pred, average='weighted')
                recall = recall_score(self.y_test, y_pred, average='weighted')
                f1 = f1_score(self.y_test, y_pred, average='weighted')
                
                # ROC AUC if probability predictions are available
                roc_auc = roc_auc_score(self.y_test, y_pred_proba) if y_pred_proba is not None else None
                
                # Confusion matrix
                cm = confusion_matrix(self.y_test, y_pred)
                
                # Cross-validation score
                cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5, scoring='accuracy')
                
                # Store results
                results[name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'roc_auc': roc_auc,
                    'confusion_matrix': cm,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'y_pred': y_pred,
                    'y_pred_proba': y_pred_proba
                }
                
                st.success(f" {name} trained successfully!")
                
            except Exception as e:
                st.error(f" Error training {name}: {str(e)}")
                
            # Update progress
            progress_bar.progress((i + 1) / len(self.models))
        
        status_text.text("Training completed!")
        self.results = results
        return results
    
    def display_model_comparison(self, results):
        """Display model performance comparison"""
        if not results:
            st.warning("No results to display")
            return
        
        # Create metrics DataFrame
        metrics_data = []
        for name, result in results.items():
            metrics_data.append({
                'Model': name,
                'Accuracy': result['accuracy'],
                'Precision': result['precision'],
                'Recall': result['recall'],
                'F1-Score': result['f1_score'],
                'ROC-AUC': result['roc_auc'] if result['roc_auc'] is not None else 0,
                'CV Mean': result['cv_mean'],
                'CV Std': result['cv_std']
            })
        
        metrics_df = pd.DataFrame(metrics_data)
        
        # Display metrics table
        st.markdown("####  Model Performance Metrics")
        st.dataframe(metrics_df.round(4))
        
        # Performance comparison charts
        self._create_performance_charts(metrics_df)
        
        # Confusion matrices
        self._display_confusion_matrices(results)
        
        # ROC curves
        self._display_roc_curves(results)
        
        # Feature importance (for tree-based models)
        self._display_feature_importance(results)
    
    def _create_performance_charts(self, metrics_df):
        """Create performance comparison charts"""
        st.markdown("####  Performance Comparison")
        
        # Select metrics to compare
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Bar chart for main metrics
            fig_bar = px.bar(
                metrics_df,
                x='Model',
                y=metrics_to_plot,
                title="Model Performance Comparison",
                barmode='group'
            )
            fig_bar.update_layout(height=400)
            st.plotly_chart(fig_bar, use_container_width=True)
        
        with col2:
            # Radar chart for comprehensive view
            fig_radar = go.Figure()
            
            for _, row in metrics_df.iterrows():
                fig_radar.add_trace(go.Scatterpolar(
                    r=[row['Accuracy'], row['Precision'], row['Recall'], row['F1-Score']],
                    theta=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                    fill='toself',
                    name=row['Model']
                ))
            
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 1])
                ),
                showlegend=True,
                title="Model Performance Radar Chart",
                height=400
            )
            st.plotly_chart(fig_radar, use_container_width=True)
    
    def _display_confusion_matrices(self, results):
        """Display confusion matrices for all models"""
        st.markdown("####  Confusion Matrices")
        
        # Create subplots for confusion matrices
        n_models = len(results)
        cols = 2
        rows = (n_models + 1) // 2
        
        fig_cm = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=list(results.keys()),
            specs=[[{"type": "heatmap"}] * cols for _ in range(rows)]
        )
        
        for i, (name, result) in enumerate(results.items()):
            row = i // cols + 1
            col = i % cols + 1
            
            cm = result['confusion_matrix']
            
            # Add heatmap
            fig_cm.add_trace(
                go.Heatmap(
                    z=cm,
                    text=cm,
                    texttemplate="%{text}",
                    textfont={"size": 12},
                    colorscale="Blues",
                    showscale=False
                ),
                row=row, col=col
            )
        
        fig_cm.update_layout(height=300 * rows, title_text="Confusion Matrices Comparison")
        st.plotly_chart(fig_cm, use_container_width=True)
    
    def _display_roc_curves(self, results):
        """Display ROC curves for models that support probability predictions"""
        st.markdown("####  ROC Curves")
        
        fig_roc = go.Figure()
        
        for name, result in results.items():
            if result['y_pred_proba'] is not None:
                fpr, tpr, _ = roc_curve(self.y_test, result['y_pred_proba'])
                auc_score = result['roc_auc']
                
                fig_roc.add_trace(go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode='lines',
                    name=f'{name} (AUC = {auc_score:.3f})',
                    line=dict(width=2)
                ))
        
        # Add diagonal line
        fig_roc.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(dash='dash', color='red')
        ))
        
        fig_roc.update_layout(
            title='ROC Curves Comparison',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            height=500
        )
        
        st.plotly_chart(fig_roc, use_container_width=True)
    
    def _display_feature_importance(self, results):
        """Display feature importance for tree-based models"""
        st.markdown("####  Feature Importance")
        
        # Find models with feature importance
        models_with_importance = {}
        for name, result in results.items():
            model = result['model']
            if hasattr(model, 'feature_importances_'):
                models_with_importance[name] = model.feature_importances_
        
        if not models_with_importance:
            st.info("No tree-based models available for feature importance analysis")
            return
        
        # Select model for feature importance
        selected_model = st.selectbox(
            "Select model for feature importance:",
            list(models_with_importance.keys())
        )
        
        if selected_model:
            importance = models_with_importance[selected_model]
            
            # Create feature importance DataFrame
            importance_df = pd.DataFrame({
                'Feature': self.feature_names,
                'Importance': importance
            }).sort_values('Importance', ascending=False)
            
            # Display top features
            col1, col2 = st.columns(2)
            
            with col1:
                # Bar chart
                fig_importance = px.bar(
                    importance_df.head(15),
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title=f'Top 15 Features - {selected_model}',
                    labels={'Importance': 'Feature Importance'}
                )
                fig_importance.update_layout(height=500)
                st.plotly_chart(fig_importance, use_container_width=True)
            
            with col2:
                # Feature importance table
                st.markdown("**Top 10 Most Important Features:**")
                st.dataframe(importance_df.head(10))
    
    def get_best_model(self):
        """Get the best performing model based on accuracy"""
        if not self.results:
            return None, None
        
        best_model_name = max(self.results.keys(), key=lambda k: self.results[k]['accuracy'])
        best_model = self.results[best_model_name]['model']
        
        return best_model_name, best_model
    
    def predict_single(self, model, features):
        """Make prediction for a single instance"""
        try:
            # Ensure features are in the right format
            if isinstance(features, dict):
                features_df = pd.DataFrame([features])
                features = features_df[self.feature_names].values
            
            prediction = model.predict(features.reshape(1, -1))[0]
            
            # Get probability if available
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(features.reshape(1, -1))[0]
                confidence = max(probabilities)
            else:
                confidence = None
            
            return prediction, confidence
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
            return None, None