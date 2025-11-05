"""
Data Preprocessing Module for AttriSense
Handles data cleaning, encoding, and preprocessing for employee attrition analysis.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import streamlit as st

class DataPreprocessor:
    """Class to handle all data preprocessing tasks"""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.categorical_columns = []
        self.numerical_columns = []
        self.target_column = 'Attrition'
        
    def preprocess_data(self, data):
        """
        Main preprocessing function that handles the entire pipeline
        
        Args:
            data (pd.DataFrame): Raw dataset
            
        Returns:
            pd.DataFrame: Preprocessed dataset
        """
        # Make a copy of the data
        df = data.copy()
        
        # Basic data cleaning
        df = self._clean_data(df)
        
        # Handle missing values
        df = self._handle_missing_values(df)
        
        # Encode categorical variables
        df = self._encode_categorical_variables(df)
        
        # Scale numerical features
        df = self._scale_numerical_features(df)
        
        return df
    
    def _clean_data(self, df):
        """
        Perform basic data cleaning
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Cleaned dataframe
        """
        # Remove unnecessary columns if they exist
        columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
        existing_columns_to_drop = [col for col in columns_to_drop if col in df.columns]
        
        if existing_columns_to_drop:
            df = df.drop(columns=existing_columns_to_drop)
            st.write(f"Dropped columns: {existing_columns_to_drop}")
        
        # Handle duplicate rows
        initial_rows = len(df)
        df = df.drop_duplicates()
        if len(df) < initial_rows:
            st.write(f"Removed {initial_rows - len(df)} duplicate rows")
        
        return df
    
    def _handle_missing_values(self, df):
        """
        Handle missing values in the dataset
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with handled missing values
        """
        # Check for missing values
        missing_values = df.isnull().sum()
        
        if missing_values.sum() > 0:
            st.write("Handling missing values...")
            
            # Separate numerical and categorical columns
            numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
            
            # Impute numerical columns with median
            if numerical_cols:
                numerical_imputer = SimpleImputer(strategy='median')
                df[numerical_cols] = numerical_imputer.fit_transform(df[numerical_cols])
            
            # Impute categorical columns with mode
            if categorical_cols:
                categorical_imputer = SimpleImputer(strategy='most_frequent')
                df[categorical_cols] = categorical_imputer.fit_transform(df[categorical_cols])
        
        return df
    
    def _encode_categorical_variables(self, df):
        """
        Encode categorical variables using Label Encoding
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with encoded categorical variables
        """
        # Identify categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        self.categorical_columns = categorical_cols
        
        # Encode categorical variables
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.label_encoders[col] = le
        
        if categorical_cols:
            st.write(f"Encoded categorical columns: {categorical_cols}")
        
        return df
    
    def _scale_numerical_features(self, df):
        """
        Scale numerical features using StandardScaler
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with scaled numerical features
        """
        # Identify numerical columns (excluding target if it's numerical)
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target column from scaling if it exists
        if self.target_column in numerical_cols:
            numerical_cols.remove(self.target_column)
        
        self.numerical_columns = numerical_cols
        
        # Scale numerical features
        if numerical_cols:
            df[numerical_cols] = self.scaler.fit_transform(df[numerical_cols])
            st.write(f"Scaled numerical columns: {numerical_cols}")
        
        return df
    
    def get_feature_names(self, df):
        """
        Get feature names for model training
        
        Args:
            df (pd.DataFrame): Preprocessed dataframe
            
        Returns:
            list: List of feature column names
        """
        feature_cols = [col for col in df.columns if col != self.target_column]
        return feature_cols
    
    def inverse_transform_categorical(self, column_name, encoded_values):
        """
        Inverse transform encoded categorical values
        
        Args:
            column_name (str): Name of the categorical column
            encoded_values: Encoded values to transform back
            
        Returns:
            Original categorical values
        """
        if column_name in self.label_encoders:
            return self.label_encoders[column_name].inverse_transform(encoded_values)
        else:
            return encoded_values
    
    def get_preprocessing_summary(self, original_df, processed_df):
        """
        Generate a summary of preprocessing steps
        
        Args:
            original_df (pd.DataFrame): Original dataframe
            processed_df (pd.DataFrame): Processed dataframe
            
        Returns:
            dict: Summary of preprocessing steps
        """
        summary = {
            'original_shape': original_df.shape,
            'processed_shape': processed_df.shape,
            'categorical_columns_encoded': len(self.categorical_columns),
            'numerical_columns_scaled': len(self.numerical_columns),
            'missing_values_handled': original_df.isnull().sum().sum(),
            'features_ready_for_ml': len(self.get_feature_names(processed_df))
        }
        
        return summary
    
    def prepare_for_prediction(self, input_data):
        """
        Prepare single row of data for prediction
        
        Args:
            input_data (dict): Dictionary containing input features
            
        Returns:
            np.array: Processed features ready for prediction
        """
        # Convert to DataFrame
        df = pd.DataFrame([input_data])
        
        # Encode categorical variables using fitted encoders
        for col in self.categorical_columns:
            if col in df.columns and col in self.label_encoders:
                try:
                    df[col] = self.label_encoders[col].transform(df[col])
                except ValueError:
                    # Handle unknown categories by using the most frequent class
                    df[col] = 0  # or use mode of training data
        
        # Scale numerical features using fitted scaler
        if self.numerical_columns:
            df[self.numerical_columns] = self.scaler.transform(df[self.numerical_columns])
        
        return df.values