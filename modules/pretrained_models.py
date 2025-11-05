"""
Pre-trained Model Loader for AttriSense
Loads pre-trained models and handles predictions
"""

import pandas as pd
import numpy as np
import pickle
import os
import streamlit as st

class PretrainedModelManager:
    """Class to manage pre-trained models"""
    
    def __init__(self):
        self.models = {}
        self.preprocessors = {}
        self.feature_names = []
        self.is_loaded = False
        
    def load_models(self):
        """Load all pre-trained models and preprocessors"""
        try:
            # Check if models directory exists
            if not os.path.exists('models'):
                st.warning(" No pre-trained models found. Please run train_models.py first.")
                return False
            
            # Load models
            model_files = {
                'Decision Tree': 'models/decision_tree_model.pkl',
                'Naive Bayes': 'models/naive_bayes_model.pkl',
                'Logistic Regression': 'models/logistic_regression_model.pkl',
                'Random Forest': 'models/random_forest_model.pkl'
            }
            
            loaded_models = {}
            for name, filepath in model_files.items():
                if os.path.exists(filepath):
                    with open(filepath, 'rb') as f:
                        loaded_models[name] = pickle.load(f)
                    st.success(f" Loaded {name}")
                else:
                    st.warning(f" Model file not found: {filepath}")
            
            self.models = loaded_models
            
            # Load preprocessors
            if os.path.exists('models/preprocessors.pkl'):
                with open('models/preprocessors.pkl', 'rb') as f:
                    self.preprocessors = pickle.load(f)
                st.success(" Loaded preprocessors")
            else:
                st.error(" Preprocessors not found")
                return False
            
            # Load feature names
            if os.path.exists('models/feature_names.pkl'):
                with open('models/feature_names.pkl', 'rb') as f:
                    self.feature_names = pickle.load(f)
                st.success(" Loaded feature names")
            else:
                st.error(" Feature names not found")
                return False
            
            self.is_loaded = True
            st.success(f" Successfully loaded {len(self.models)} pre-trained models!")
            return True
            
        except Exception as e:
            st.error(f" Error loading models: {str(e)}")
            return False
    
    def preprocess_data(self, data):
        """Preprocess new data using saved preprocessors"""
        if not self.is_loaded:
            raise ValueError("Models not loaded. Call load_models() first.")
        
        df = data.copy()
        
        # Handle missing features
        for feature in self.feature_names:
            if feature not in df.columns:
                # Add missing feature with default value
                if feature in self.preprocessors['label_encoders']:
                    df[feature] = 'Unknown'
                else:
                    df[feature] = 0
        
        # Select only required features
        df = df[self.feature_names]
        
        # Encode categorical variables
        for column, encoder in self.preprocessors['label_encoders'].items():
            if column in df.columns:
                # Handle unknown categories
                try:
                    df[column] = encoder.transform(df[column])
                except ValueError:
                    # For unknown categories, use the most frequent class (0)
                    df[column] = 0
        
        # Scale numerical features
        numerical_cols = self.preprocessors['numerical_columns']
        if numerical_cols:
            existing_numerical = [col for col in numerical_cols if col in df.columns]
            if existing_numerical:
                df[existing_numerical] = self.preprocessors['scaler'].transform(df[existing_numerical])
        
        return df
    
    def predict(self, model_name, data):
        """Make predictions using a specific model"""
        if not self.is_loaded:
            raise ValueError("Models not loaded. Call load_models() first.")
        
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found.")
        
        # Preprocess data
        processed_data = self.preprocess_data(data)
        
        # Make prediction
        model = self.models[model_name]
        prediction = model.predict(processed_data)
        
        # Get probability if available
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(processed_data)
            confidence = np.max(probabilities, axis=1)
        else:
            confidence = None
        
        # Convert predictions back to labels
        target_encoder = self.preprocessors['target_encoder']
        prediction_labels = target_encoder.inverse_transform(prediction)
        
        return prediction_labels, confidence
    
    def get_model_info(self):
        """Get information about loaded models"""
        if not self.is_loaded:
            return None
        
        return {
            'models': list(self.models.keys()),
            'features': len(self.feature_names),
            'feature_names': self.feature_names
        }
    
    def get_best_model(self):
        """Get the name of the best performing model"""
        # For now, return Random Forest as it typically performs well
        # In a real scenario, you'd load performance metrics
        if 'Random Forest' in self.models:
            return 'Random Forest'
        elif self.models:
            return list(self.models.keys())[0]
        else:
            return None