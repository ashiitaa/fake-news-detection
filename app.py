import streamlit as st
import joblib

# Load model and vectorizer
vectorizer = joblib.load('vectorizer.jb')
model = joblib.load('lr_model.jb')

st.title("Fake News Detector")

# Input box
user_input = st.text_area("Enter news text:")

if st.button("Predict"):
    if user_input:
        transformed = vectorizer.transform([user_input])
        prediction = model.predict(transformed)

        if prediction[0] == 1:
            st.success("Real News ✅")
        else:
            st.error("Fake News ❌")
    else:
        st.warning("Please enter some text")
