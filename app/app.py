import streamlit as st
import os
import joblib
import pandas as pd

st.set_page_config(page_title="Fraud Detection System",page_icon="🔍",layout="wide")

# Main Project Folder
project_folder = os.path.abspath(os.path.join(os.path.dirname(__file__),".."))

# Model file paths
model_path = os.path.join(project_folder,"models","random_forest.pkl")
threshold_path = os.path.join(project_folder,"models","thresholds.pkl")

# Load Trained model and threshold 
model = joblib.load(model_path)
threshold = joblib.load(threshold_path)

st.success("Fraud Detection Model loaded Successfully")

st.title("Intelligent Fraud Detection System")
st.caption("AI-Powered credit card transaction monitoring"
           "and fraud risk analysis")
st.divider()

def reset_inputs():
        st.session_state["amount"]=100.0
        st.session_state["time"]=0.0

        for i in range(1,29):
            st.session_state[f"V{i}"]=0.0

st.header("Transaction Details")

col1,col2=st.columns(2)
with col1:
    amount = st.number_input("Transaction Amount",min_value =0.0,value=100.0,key="amount")

with col2:
    time = st.number_input("Transaction Time",min_value=0.0,value=0.0,key="time")



st.subheader("Transaction Features")

features = {}
feature_columns =st.columns(4)


for i in range(1,29):
    with feature_columns[(i-1)%4]:
        features[f"V{i}"] = st.number_input(f"V{i}",value=0.0,key=f"V{i}")


st.button("Reset Inputs",on_click=reset_inputs)



if st.button("Predict Transaction"):
    input_data = {"Time":time,
                  **features,
                  "Amount": amount}

    input_df = pd.DataFrame([input_data])

    # Arrange features in exact training order
    input_df = input_df[model.feature_names_in_]

    # calculate fraud probability
    fraud_probability = model.predict_proba(input_df)[0][1]

    # compare probability with saved threshold
    prediction = int(fraud_probability >= threshold)

    st.subheader("Prediction Result")

    col1,col2 = st.columns(2)

    with col1:
        st.metric("Fraud Probability",f"{fraud_probability * 100:.2f}%")

    with col2:
        if prediction==1:
            st.error("High Risk: Potential Fraud")
        else:
            st.success("Low Risk: Legitimate")

    st.progress(float(fraud_probability))

    

    st.divider()
    st.subheader("Transaction Summary")

    summary_col1, summary_col2,summary_col3 = st.columns(3)

    with summary_col1:
        st.metric("Transaction Amount",f"{amount:.2f}")

    with summary_col2:
        st.metric("Transaction Time",f"{time:.0f} sec")

    with summary_col3:
        if prediction == 1:
            st.metric("Risk Satus","Fraud")
        else:
            st.metric("Risk Status","Legitimate")


st.divider()

st.header("How Fraud Detection Works")

st.write("""
Our application uses a trained Random Forest Classifier
to identify potentially fraudulent credit card transactions.

**How it works:**

1. Enter transaction details and all 28 anonymized features.
2. The trained model analyses the transaction.
3. The model calculates the probability of fraud.
4. The probability is compared against the selected threshold.
5. The application displays the final classification.
""")

st.info(
    f"Our current classification threshold is "
    f"{threshold * 100:.0f}%."
)