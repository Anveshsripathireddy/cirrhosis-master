import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib

@st.cache_data()
def load_data():
    df = pd.read_csv("balanced_cirrhosis.csv")
    X = df[["N_Days", "Status", "Drug", "Age", "Sex", "Ascites", 
            "Hepatomegaly", "Spiders", "Edema", "Bilirubin", 
            "Cholesterol", "Albumin", "Copper", "Alk_Phos", 
            "SGOT", "Tryglicerides", "Platelets", "Prothrombin"]]
    y = df['Stage'].astype(int)
    return df, X, y

@st.cache_data()
def train_model(X, y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    base_models = [
        ('random_forest', RandomForestClassifier(random_state=42)),
        ('svm', SVC(probability=True, random_state=42))
    ]
    meta_model = LogisticRegression(random_state=42, solver='liblinear')
    stacking_model = StackingClassifier(estimators=base_models, final_estimator=meta_model)
    stacking_model.fit(X_train, y_train)
    joblib.dump(stacking_model, "stacking_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    score = stacking_model.score(X_test, y_test)
    return stacking_model, score

def predict(X, y, features):
    try:
        stacking_model = joblib.load("stacking_model.pkl")
        scaler = joblib.load("scaler.pkl")
    except FileNotFoundError:
        stacking_model, score = train_model(X, y)
    else:
        X_scaled = scaler.transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
        score = stacking_model.score(X_test, y_test)
    features_scaled = scaler.transform(np.array(features).reshape(1, -1))
    predicted_stage = stacking_model.predict(features_scaled)[0]
    return predicted_stage, score