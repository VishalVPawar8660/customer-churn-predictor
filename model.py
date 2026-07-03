import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from xgboost import XGBClassifier

def preprocess_data(df):
    df = df.copy()
    
    # Drop ID column if exists
    if 'CustomerID' in df.columns:
        df.drop('CustomerID', axis=1, inplace=True)
    
    # Encode categorical columns
    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        if col != 'Churn':
            df[col] = le.fit_transform(df[col])
    
    # Encode target if it's text
    if df['Churn'].dtype == 'object':
        df['Churn'] = le.fit_transform(df['Churn'])
    
    return df

def train_model(df):
    df = preprocess_data(df)
    
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': round(accuracy_score(y_test, y_pred) * 100, 2),
        'roc_auc': round(roc_auc_score(y_test, y_prob) * 100, 2),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'roc_curve': roc_curve(y_test, y_prob),
        'feature_importance': dict(zip(X.columns, model.feature_importances_)),
        'X_columns': list(X.columns)
    }
    
    return model, metrics

def predict_churn(model, df, original_df):
    df_processed = preprocess_data(original_df.copy())
    X = df_processed.drop('Churn', axis=1) if 'Churn' in df_processed.columns else df_processed
    
    probs = model.predict_proba(X)[:, 1]
    preds = model.predict(X)
    
    result_df = original_df.copy()
    result_df['Churn_Probability'] = (probs * 100).round(1)
    result_df['Prediction'] = ['🔴 Will Churn' if p == 1 else '🟢 Will Stay' for p in preds]
    
    return result_df