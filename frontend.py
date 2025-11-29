import streamlit as st
import requests
import pandas as pd
import json

# Configuration
BACKEND_URL = "http://127.0.0.1:8000/api/v1/generate"

st.set_page_config(page_title="AI Payment Reminder", layout="wide")

st.title("📱 Telecom AI Payment Reminder Generator")
st.markdown("""
Generate personalized, tone-appropriate collection messages based on customer risk profiles.
""")

# Layout: Sidebar for inputs
with st.sidebar:
    st.header("Configuration")
    customer_id_input = st.text_input("Enter Customer ID", value="7590-VHVEG")
    
    st.markdown("---")
    st.subheader("Custom Template (Optional)")
    use_custom = st.checkbox("Override Default Template")
    custom_template = ""
    if use_custom:
        custom_template = st.text_area(
            "Template", 
            value="Hi {name}, your bill of ${amount} is due on {due_date}. Please pay."
        )
    
    st.markdown("---")
    use_llm = st.toggle("Use LLM (GPT-4)", value=True)
    
    generate_btn = st.button("Generate Message", type="primary")

# Main Display Area
col1, col2 = st.columns([1, 1])

if generate_btn and customer_id_input:
    with st.spinner("Analyzing customer profile and generating message..."):
        try:
            payload = {
                "customer_id": customer_id_input,
                "template_text": custom_template if use_custom else None,
                "use_llm": use_llm
            }
            
            response = requests.post(BACKEND_URL, json=payload)
            
            if response.status_code == 200:
                data = response.json()
                
                # Column 1: Customer Insight
                with col1:
                    st.subheader("🔍 Customer Profile")
                    
                    # Determine color based on category
                    cat_color = "blue"
                    if "Critical" in data['category']: cat_color = "orange"
                    if "Habitual" in data['category']: cat_color = "red"
                    if "Occasional" in data['category']: cat_color = "green"
                    
                    st.markdown(f"**Category:** :{cat_color}[{data['category']}]")
                    st.metric(label="Risk Score", value=data['risk_score'])
                    st.text(f"Model Used: {data['model_used']}")
                    st.text(f"Log ID: {data['log_id']}")

                # Column 2: The Message
                with col2:
                    st.subheader("📨 Generated Message")
                    st.info(data['message'])
                    
                    st.download_button(
                        label="Download Message",
                        data=data['message'],
                        file_name=f"reminder_{data['customer_id']}.txt",
                        mime="text/plain"
                    )
                    
            else:
                st.error(f"Error {response.status_code}: {response.text}")
                
        except requests.exceptions.ConnectionError:
            st.error("Could not connect to Backend. Is 'backend.py' running?")

# Display Sample Data Table at the bottom
st.markdown("---")
with st.expander("View Raw Data Sample (Loaded from CSV)"):
    try:
        df = pd.read_csv("labeled_customer_data (1).csv")
        st.dataframe(df.head(10))
    except Exception as e:
        st.warning("Could not load local CSV file for preview.")