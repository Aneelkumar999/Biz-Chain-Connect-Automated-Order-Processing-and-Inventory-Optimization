import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import logging

# Purpose: Clean and engineer features for time-series forecasting.
# Why: Features like lags and rolling windows capture temporal dependencies essential for demand prediction.

logger = logging.getLogger(__name__)

class DataPreprocessor:
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.label_encoders = {}
        self.cat_cols = ['Category', 'Region', 'Customer_Type']
        
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = self._clean_data(df)
        df = self._generate_features(df)
        df = self._encode_and_scale(df, fit=True)
        df.dropna(inplace=True)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = self._clean_data(df)
        df = self._generate_features(df)
        df = self._encode_and_scale(df, fit=False)
        df.fillna(method='bfill', inplace=True)
        return df

    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        # 1. Missing value handling
        for col in df.columns:
            if df[col].dtype in ['float64', 'int64']:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
        
        # 2. Outlier detection (IQR method for Units_Sold)
        if 'Units_Sold' in df.columns:
            Q1 = df['Units_Sold'].quantile(0.25)
            Q3 = df['Units_Sold'].quantile(0.75)
            IQR = Q3 - Q1
            df['Units_Sold'] = np.clip(df['Units_Sold'], Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)
            
        # 3. Time-series preprocessing
        df['Order_Date'] = pd.to_datetime(df['Order_Date'])
        df = df.sort_values(by=['Product_ID', 'Order_Date']).reset_index(drop=True)
        return df

    def _generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Temporal features
        df['Day'] = df['Order_Date'].dt.day
        df['Week'] = df['Order_Date'].dt.isocalendar().week.astype(int)
        df['Month'] = df['Order_Date'].dt.month
        df['Year'] = df['Order_Date'].dt.year
        df['Weekday'] = df['Order_Date'].dt.weekday
        
        # Cyclical encoding
        df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
        df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
        df['Weekday_sin'] = np.sin(2 * np.pi * df['Weekday'] / 7)
        df['Weekday_cos'] = np.cos(2 * np.pi * df['Weekday'] / 7)
        
        # Lag and Rolling features
        df['lag_1'] = df.groupby('Product_ID')['Units_Sold'].shift(1)
        df['lag_7'] = df.groupby('Product_ID')['Units_Sold'].shift(7)
        df['lag_30'] = df.groupby('Product_ID')['Units_Sold'].shift(30)
        df['rolling_mean'] = df.groupby('Product_ID')['Units_Sold'].transform(lambda x: x.rolling(window=7).mean())
        df['rolling_std'] = df.groupby('Product_ID')['Units_Sold'].transform(lambda x: x.rolling(window=7).std())
        
        return df

    def _encode_and_scale(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        # Label Encoding
        for col in self.cat_cols:
            if col in df.columns:
                if fit:
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    le = self.label_encoders.get(col)
                    if le:
                        df[col] = le.transform(df[col].astype(str))
        
        # Feature Scaling
        exclude = ['Order_Date', 'Product_ID', 'Product_Name', 'Units_Sold']
        num_cols = [c for c in df.columns if c not in exclude and df[c].dtype in ['float64', 'int64', 'int32']]
        
        if fit:
            df[num_cols] = self.scaler.fit_transform(df[num_cols])
        else:
            df[num_cols] = self.scaler.transform(df[num_cols])
        return df
