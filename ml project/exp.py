import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(page_title="Student Predictor", layout="centered")

# ------------------------------
# LOAD DATA
# ------------------------------
df = pd.read_csv("student-mat.csv", sep=';')

# ------------------------------
# IMPROVED RISK LOGIC
# ------------------------------
def risk_label(g1, g2, g3):
    avg = (g1 + g2 + g3) / 3
    if avg >= 15:
        return "Low"
    elif avg >= 10:
        return "Medium"
    else:
        return "High"

df['risk_level'] = df.apply(lambda x: risk_label(x['G1'], x['G2'], x['G3']), axis=1)

# ------------------------------
# ENCODING
# ------------------------------
df = pd.get_dummies(df)

# ------------------------------
# FEATURES
# ------------------------------
X = df.drop(['G3', 'risk_level_High', 'risk_level_Low', 'risk_level_Medium'], axis=1)
y_grade = df['G3']
y_risk = df[['risk_level_High', 'risk_level_Medium', 'risk_level_Low']].idxmax(axis=1)

# ------------------------------
# SCALING
# ------------------------------
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------
# TRAIN MODEL
# ------------------------------
X_train, X_test, y_grade_train, y_grade_test = train_test_split(
    X_scaled, y_grade, test_size=0.2, random_state=42
)

_, _, y_risk_train, y_risk_test = train_test_split(
    X_scaled, y_risk, test_size=0.2, random_state=42
)

rf_reg = RandomForestRegressor(n_estimators=150, random_state=42)
rf_clf = RandomForestClassifier(n_estimators=150, random_state=42)

rf_reg.fit(X_train, y_grade_train)
rf_clf.fit(X_train, y_risk_train)

# ------------------------------
# UI TITLE
# ------------------------------
st.title("🎓 Student Grade & Risk Predictor")

st.markdown("Enter student details below:")

# ------------------------------
# INPUT FIELDS (UPDATED UI)
# ------------------------------
st.subheader("Student Information")

age = st.number_input("Age", min_value=15, max_value=22, value=17)

studytime = st.selectbox(
    "Study Time (1-4)",
    options=[1, 2, 3, 4],
    help="1: <2 hrs, 2: 2-5 hrs, 3: 5-10 hrs, 4: >10 hrs"
)

failures = st.number_input("Past Failures", min_value=0, max_value=3, value=0)

absences = st.number_input("Absences", min_value=0, max_value=100, value=5)

G1 = st.number_input("First Grade (G1)", min_value=0, max_value=20, value=10)

G2 = st.number_input("Second Grade (G2)", min_value=0, max_value=20, value=10)

st.markdown("---")

# ------------------------------
# PREDICTION
# ------------------------------
if st.button("Predict"):

    input_df = pd.DataFrame(np.zeros((1, len(X.columns))), columns=X.columns)

    input_df.at[0, 'age'] = age
    input_df.at[0, 'studytime'] = studytime
    input_df.at[0, 'failures'] = failures
    input_df.at[0, 'absences'] = absences
    input_df.at[0, 'G1'] = G1
    input_df.at[0, 'G2'] = G2

    input_scaled = scaler.transform(input_df)

    grade_pred = rf_reg.predict(input_scaled)[0]
    risk_pred = rf_clf.predict(input_scaled)[0]
    risk_pred = risk_pred.replace("risk_level_", "")

    st.subheader("📊 Prediction Result")

    st.success(f"Predicted Final Grade (G3): {round(grade_pred, 2)}")

    if risk_pred == "Low":
        st.success(f"Risk Level: {risk_pred}")
    elif risk_pred == "Medium":
        st.warning(f"Risk Level: {risk_pred}")
    else:
        st.error(f"Risk Level: {risk_pred}")

# ------------------------------
# FEATURE IMPORTANCE GRAPH
# ------------------------------
st.markdown("---")
st.subheader("📈 Top Features Affecting Grades")

importance = rf_reg.feature_importances_
feature_names = X.columns

imp_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance
}).sort_values(by='Importance', ascending=False).head(8)

fig, ax = plt.subplots()
ax.barh(imp_df['Feature'], imp_df['Importance'])
ax.invert_yaxis()

st.pyplot(fig)