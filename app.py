import streamlit as st
import pickle
import numpy as np

# load the model and scalar
model=pickle.load(open('models/logistic.pkl','rb'))
scalar=pickle.load(open('models/scalar.pkl','rb'))


st.title("Heart Disease Prediction")
st.sidebar.header("Patient Information")

age=st.sidebar.number_input('Age',min_value=1,max_value=120)
sex=st.sidebar.selectbox('sex',['Male','Female'])
cp = st.sidebar.selectbox(
    "Chest Pain Type",
    [0,1,2,3]
)
trestbps = st.sidebar.number_input(
    "Resting Blood Pressure"
)
chol = st.sidebar.number_input(
    "Cholesterol"
)

fbs = st.sidebar.selectbox(
    "Fasting Blood Sugar > 120",
    [0,1]
)

restecg = st.sidebar.selectbox(
    "Rest ECG",
    [0,1,2]
)

thalach = st.sidebar.number_input(
    "Maximum Heart Rate"
)
exang = st.sidebar.selectbox(
    "Exercise Induced Angina",
    [0,1]
)

oldpeak = st.sidebar.number_input(
    "Old Peak",
    min_value=0.0,
    step=0.1
)

slope = st.sidebar.selectbox(
    "Slope",
    [0,1,2]
)

ca = st.sidebar.selectbox(
    "Major Vessels",
    [0,1,2,3,4]
)

thal = st.sidebar.selectbox(
    "Thal",
    [0,1,2,3]
)

if st.button('Predict'):

    if(
        age == 0 or
        trestbps == 0 or
        chol == 0 or
        thalach == 0
    ):
        st.warning("Please fill all required fields.")
    else:

        sex=1 if sex == 'Male' else 0

        input_data = np.array([[
            age,
            sex,
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal
        ]])

        scaled_data=scalar.transform(input_data)
        prediction=model.predict(scaled_data)

        if prediction[0] == 1:
            st.error("⚠️ Heart Disease Detected")
        else:
            st.success("✅ No Heart Disease Detected")