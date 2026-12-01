"""Deploy team, week 1: Streamlit wireframe. Talks to the API only.
Run from the repo root:  streamlit run deploy/app.py
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("Book Recommender")
user_id = st.number_input("Reader ID", min_value=1, value=1, step=1)
n = st.slider("How many books?", 1, 20, 10)

if st.button("Recommend"):
    try:
        resp = requests.post(
            f"{API_URL}/recommend", json={"user_id": int(user_id), "n": n}, timeout=30
        )
        resp.raise_for_status()
        for rec in resp.json()["recommendations"]:
            st.write(f"**{rec['title']}** by {rec['authors']} - predicted rating {rec['predicted_rating']:.2f}")
    except requests.RequestException as e:
        st.error(f"Could not reach the API: {e}")
