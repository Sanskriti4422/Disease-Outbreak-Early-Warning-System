
import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from google import genai
from dotenv import load_dotenv
from PIL import Image
import os

st.set_page_config(
    page_title="Disease Outbreak Dashboard",
    page_icon="🐔",
    layout="centered"
)
st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1, h2, h3 {
    color: #2E8B57;
}

[data-testid="metric-container"] {
    background-color: #1E1E1E;
    border: 1px solid #2E8B57;
    padding: 15px;
    border-radius: 10px;
    text-align: center;
}

.stButton>button {
    background-color: #2E8B57;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 16px;
}

.stDownloadButton>button {
    background-color: #FF4B4B;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
}

.sidebar .sidebar-content {
    background-color: #111827;
}

</style>
""", unsafe_allow_html=True)

# Load dataset
df = pd.read_csv("data/poultry_outbreak_data.csv")
load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Title
st.markdown("""
<h1 style='text-align: center; color: #2E8B57;'>
🐔 Disease Outbreak Early Warning System
</h1>

<h4 style='text-align: center; color: gray;'>
AI-Powered Poultry Disease Surveillance Dashboard
</h4>
""", unsafe_allow_html=True)
# Sidebar
st.sidebar.title("Dashboard Filters")
st.sidebar.markdown("""
---
### About
This dashboard analyzes poultry disease outbreak data and provides outbreak insights and risk assessment.
---
""")

selected_country = st.sidebar.selectbox(
    "Select Country",
    ["All"] + list(df["country"].dropna().unique())
)

selected_disease = st.sidebar.selectbox(
    "Select Disease",
    ["All"] + list(df["disease"].dropna().unique())
)

# Apply filters
filtered_df = df.copy()

if selected_country != "All":
    filtered_df = filtered_df[filtered_df["country"] == selected_country]

if selected_disease != "All":
    filtered_df = filtered_df[filtered_df["disease"] == selected_disease]

# Download filtered dataset
csv = filtered_df.to_csv(index=False).encode('utf-8')

st.download_button(
    label="📥 Download Filtered Report",
    data=csv,
    file_name='filtered_outbreak_report.csv',
    mime='text/csv',
)


# Show dataset
if st.checkbox("Show Dataset", key="dataset_checkbox"):
    st.dataframe(df.head())

st.markdown("""
This dashboard analyzes poultry disease outbreaks and predicts outbreak risk levels.
""")

# KPI Cards
total_cases = filtered_df["confirmed_cases"].sum()
total_countries = filtered_df["country"].nunique()
total_diseases = filtered_df["disease"].nunique()
total_records = len(filtered_df)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", total_records)
col2.metric("Countries", total_countries)
col3.metric("Diseases", total_diseases)
col4.metric("Total Outbreaks", len(filtered_df))
st.markdown("---")


# Top diseases
st.subheader("Top Poultry Diseases")

top_diseases = filtered_df["disease"].value_counts().head(10)

fig, ax = plt.subplots(figsize=(10,5))

sns.barplot(
    x=top_diseases.values,
    y=top_diseases.index,
    ax=ax
)

plt.xlabel("Cases")
plt.ylabel("Disease")

st.pyplot(fig)
# Pie Chart
st.subheader("Disease Distribution")

disease_counts = filtered_df["disease"].value_counts().head(5)

fig3, ax3 = plt.subplots(figsize=(7,7))

ax3.pie(
    disease_counts.values,
    labels=disease_counts.index,
    autopct='%1.1f%%'
)

st.pyplot(fig3)
# Time Trend Analysis
st.subheader("Outbreak Trend Over Time")

# Convert date column
filtered_df["date_reported"] = pd.to_datetime(
    filtered_df["date_reported"],
    errors="coerce"
)

# Count outbreaks by date
trend_data = (
    filtered_df.groupby("date_reported")
    .size()
    .reset_index(name="outbreak_count")
)

# Plot
fig4, ax4 = plt.subplots(figsize=(12,5))

sns.lineplot(
    data=trend_data,
    x="date_reported",
    y="outbreak_count",
    ax=ax4
)

plt.xticks(rotation=45)

st.pyplot(fig4)
# Heatmap Analysis
st.subheader("Correlation Heatmap")

# Select numeric columns
numeric_df = filtered_df[["confirmed_cases", "deaths"]]

# Correlation matrix
corr = numeric_df.corr()

# Plot heatmap
fig5, ax5 = plt.subplots(figsize=(6,4))

sns.heatmap(
    corr,
    annot=True,
    cmap="Blues",
    ax=ax5
)

st.pyplot(fig5)
# AI Insights
st.subheader("🤖 AI Insights")

selected_country_name = selected_country

most_common_disease = filtered_df["disease"].value_counts().idxmax()

avg_cases = filtered_df["confirmed_cases"].mean()

st.info(f"""
📌 📌 Selected country: {selected_country_name}

📌 Most common disease: {most_common_disease}

📌 Average confirmed cases: {round(avg_cases, 2)}
""")

# Disease Summary Table
st.subheader("📋 Disease Summary")

disease_summary = (
    filtered_df.groupby("disease")
    .size()
    .reset_index(name="Incidents")
)



st.dataframe(disease_summary)
# Country distribution
st.subheader("Top Affected Countries")

top_countries = filtered_df["country"].value_counts().head(10)

fig2, ax2 = plt.subplots(figsize=(10,5))

sns.barplot(
    x=top_countries.values,
    y=top_countries.index,
    ax=ax2
)

plt.xlabel("Incidents")
plt.ylabel("Country")

st.pyplot(fig2)

# Risk Prediction Section
st.subheader("🚨 AI-Based Risk Prediction")

confirmed_cases = st.number_input(
    "Enter Confirmed Cases",
    min_value=0
)

deaths = st.number_input(
    "Enter Death Count",
    min_value=0
)


# Risk Score Formula
risk_score = confirmed_cases * 0.7 + deaths * 1.3

if risk_score == 0:
    risk = "Low"
elif risk_score < 50:
    risk = "Medium"
else:
    risk = "High"

if st.button("Predict Risk"):

    if risk == "Low":
        st.success(f"🟢 Predicted Risk Level: {risk}")

    elif risk == "Medium":
        st.warning(f"🟡 Predicted Risk Level: {risk}")

    else:
        st.error(f"🔴 Predicted Risk Level: {risk}")

    st.metric(
        label="Risk Score",
        value=round(risk_score, 2)
    )

# Poultry Image Analysis
st.subheader("🐔 Poultry Image Analysis")

uploaded_files = st.file_uploader(
    "Upload Poultry Images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if uploaded_files:

    st.success(f"{len(uploaded_files)} image(s) uploaded successfully!")

    for uploaded_file in uploaded_files:

        st.image(
            uploaded_file,
            caption=uploaded_file.name,
            use_container_width=True
        )

        image = Image.open(uploaded_file)

        with st.spinner("Analyzing image..."):

            try:
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[
                        image,
                        """
                        Analyze this poultry/chick image.

                        Give:
                        1. Observations
                        2. Possible health concerns
                        3. Recommendations

                        Keep response concise.
                        """
                    ]
                )

                st.info(response.text)

            except Exception as e:
                st.warning(
                    f"AI analysis temporarily unavailable: {e}"
                )

        st.markdown("---")

# Footer
st.markdown(
    "<center>Developed by Sanskriti Chobe | Disease Outbreak Early Warning System</center>",
    unsafe_allow_html=True
)