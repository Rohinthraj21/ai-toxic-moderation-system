import streamlit as st
import pickle

model = pickle.load(open("model/toxic_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

st.title("AI Toxic Content Moderation System")

comment = st.text_area("Enter a comment")

if st.button("Analyze Comment"):

    vec = vectorizer.transform([comment])
    result = model.predict(vec)

    if result == 1:
        st.error("⚠ Toxic Comment Detected")
    else:
        st.success("✅ Safe Comment")