import streamlit as st
import pandas as pd
from google import genai
from pydantic import BaseModel, Field
from typing import Optional

client = genai.Client()

data = [
    {"associate": "Alex R.", "zone": "Zone A (Fast)", "shift": "Morning", "units_picked": 420, "hours": 4.0, "standard_uph": 100, "travel_pct": 38},
    {"associate": "Maria S.", "zone": "Zone A (Fast)", "shift": "Morning", "units_picked": 460, "hours": 4.0, "standard_uph": 100, "travel_pct": 35},
    {"associate": "Devon K.", "zone": "Zone B (Bulk)", "shift": "Morning", "units_picked": 190, "hours": 4.0, "standard_uph": 60,  "travel_pct": 62},
    {"associate": "Priya M.", "zone": "Zone C (Cold)", "shift": "Evening", "units_picked": 260, "hours": 4.0, "standard_uph": 75,  "travel_pct": 54},
    {"associate": "Jordan T.", "zone": "Zone B (Bulk)", "shift": "Evening", "units_picked": 250, "hours": 4.0, "standard_uph": 60,  "travel_pct": 48},
    {"associate": "Samira L.", "zone": "Zone C (Cold)", "shift": "Morning", "units_picked": 310, "hours": 4.0, "standard_uph": 75,  "travel_pct": 44},
]

df = pd.DataFrame(data)
df["actual_uph"] = df["units_picked"] / df["hours"]
df["pct_to_standard"] = ((df["actual_uph"] / df["standard_uph"]) * 100).round(1)

class LaborFilter(BaseModel):
    zone: Optional[str] = Field(None, description="Filter by zone: 'Zone A (Fast)', 'Zone B (Bulk)', or 'Zone C (Cold)'")
    shift: Optional[str] = Field(None, description="Filter by shift: 'Morning' or 'Evening'")
    max_pct_to_standard: Optional[float] = Field(None, description="Filter workers below this % to standard (e.g., 100.0)")
    min_travel_pct: Optional[int] = Field(None, description="Filter workers with travel_pct above this number")
    supervisor_summary: str = Field(..., description="A brief 1-sentence operational takeaway for a warehouse supervisor")

st.title("🏭 Warehouse LMS AI Assistant")
st.caption("Prototype: Natural Language Labor & Performance Filter")

st.subheader("Live Shift Labor Logs")
st.dataframe(df, use_container_width=True)

query = st.text_input(
    "Ask a supervisor question:",
    placeholder="e.g., Who is performing below 100% standard or spending over 50% time traveling?"
)

if query:
    prompt = f"""
    You are a Warehouse Labor Management System (LMS) assistant.
    Convert the supervisor's question into structured filter parameters for this dataset:
    Columns: {list(df.columns)}
    Sample rows: {df.head(2).to_dict(orient='records')}
    
    Question: {query}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": LaborFilter,
            "temperature": 0.0,
        },
    )

    parsed = LaborFilter.model_validate_json(response.text)

    filtered_df = df.copy()
    if parsed.zone:
        filtered_df = filtered_df[filtered_df["zone"] == parsed.zone]
    if parsed.shift:
        filtered_df = filtered_df[filtered_df["shift"] == parsed.shift]
    if parsed.max_pct_to_standard is not None:
        filtered_df = filtered_df[filtered_df["pct_to_standard"] < parsed.max_pct_to_standard]
    if parsed.min_travel_pct is not None:
        filtered_df = filtered_df[filtered_df["travel_pct"] > parsed.min_travel_pct]

    st.success(f"**Supervisor Note:** {parsed.supervisor_summary}")
    st.dataframe(filtered_df, use_container_width=True)
    
    with st.expander("See Raw JSON Output from Gemini"):
        st.json(parsed.model_dump())
