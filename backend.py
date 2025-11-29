import os
# Try to get the URL from environment variables, default to localhost if not found
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000/api/v1/generate")
import pandas as pd
import datetime
import csv
import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables (Create a .env file with OPENAI_API_KEY=sk-...)
load_dotenv()

app = FastAPI(title="Payment Reminder GenAI")

# --- CONFIGURATION ---
DATA_FILE = r"C:\Users\DELL\OneDrive\Documents\Streamlitt\labeled_customer_data_1000.csv"
AUDIT_LOG_FILE = "generated_messages_log.csv"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Initialize OpenAI Client
client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# --- DATA LOADING ---
try:
    # Load data into memory on startup
    customer_db = pd.read_csv(DATA_FILE)
    # Clean column names to remove potential whitespace
    customer_db.columns = customer_db.columns.str.strip()
    # Ensure Customer ID is string
    customer_db['Customer ID'] = customer_db['Customer ID'].astype(str)
    print(f"Loaded {len(customer_db)} customer records.")
except FileNotFoundError:
    print(f"Error: {DATA_FILE} not found. Please ensure the file is in the directory.")
    customer_db = pd.DataFrame()

# --- PYDANTIC MODELS ---
class GenerateRequest(BaseModel):
    customer_id: str
    template_text: Optional[str] = None
    use_llm: bool = True

class GenerateResponse(BaseModel):
    customer_id: str
    category: str
    risk_score: float
    message: str
    model_used: str
    log_id: str

# --- HELPER FUNCTIONS ---

def get_default_template(category: str) -> str:
    """Returns a base template based on the category if user doesn't provide one."""
    templates = {
        "Critical Customer": "Hi {name}, we value our partnership. We noticed a balance of ${amount}. Let's discuss a plan that works for you.",
        "Habitual Defaulter": "Urgent: {name}, your payment of ${amount} is overdue. Service suspension is imminent. Pay immediately.",
        "Occasional Defaulter": "Hi {name}, just a friendly reminder that your bill of ${amount} is due on {due_date}. Thanks for staying with us!",
        "Default": "Hi {name}, please pay your outstanding balance of ${amount}."
    }
    return templates.get(category, templates["Default"])

def mock_llm_generation(prompt: str, category: str) -> str:
    """Fallback rule-based generator if OpenAI key is missing."""
    # Extract key info from prompt for the mock
    return f"[MOCK LLM - {category}] Based on your data, please clear your dues. (Real LLM requires API Key)"

def call_openai_llm(system_prompt: str, user_prompt: str) -> str:
    """Calls OpenAI API."""
    if not client:
        return "Error: OpenAI API Key not configured."
    
    try:
        response = client.chat.completions.create(
            model="gpt-4", # or gpt-3.5-turbo
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=150
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"LLM Error: {str(e)}"

def log_transaction(log_data: dict):
    """Logs the generation event to a CSV file."""
    file_exists = os.path.isfile(AUDIT_LOG_FILE)
    with open(AUDIT_LOG_FILE, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=log_data.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(log_data)

# --- API ENDPOINTS ---

@app.post("/api/v1/generate", response_model=GenerateResponse)
async def generate_message(req: GenerateRequest):
    # 1. Lookup Customer
    customer_row = customer_db[customer_db['Customer ID'] == req.customer_id]
    
    if customer_row.empty:
        raise HTTPException(status_code=404, detail=f"Customer {req.customer_id} not found.")
    
    # Flatten single row to dict
    cust_data = customer_row.iloc[0].to_dict()
    
    # 2. Extract Features
    category = cust_data.get('PaymentBehaviourClass', 'Unknown')
    monthly_charges = cust_data.get('Monthly Charges', 0)
    risk_score = cust_data.get('risk_score', 0)
    tenure = cust_data.get('Tenure', 0)
    
    # Mocking dynamic data not in CSV
    due_date = (datetime.date.today() + datetime.timedelta(days=5)).strftime("%Y-%m-%d")
    dummy_name = "Valued Customer" # CSV has no name, using placeholder
    
    # 3. Select Template
    template_to_use = req.template_text if req.template_text else get_default_template(category)
    
    # 4. Construct Prompt
    system_instruction = (
        "You are an empathetic but professional telecom collection agent. "
        "Rewrite the provided template to suit the customer's risk category. "
        "Keep it short (under 50 words). "
        "For 'Critical Customer': Be very polite, focus on retention. "
        "For 'Occasional Defaulter': Be casual and friendly. "
        "For 'Habitual Defaulter': Be firm and emphasize consequences."
    )

    user_prompt = f"""
    Customer Context:
    - ID: {req.customer_id}
    - Category: {category}
    - Risk Score: {risk_score}
    - Tenure: {tenure} months
    - Monthly Bill: ${monthly_charges}
    - Due Date: {due_date}
    
    Base Template: "{template_to_use}"
    
    Task: Fill placeholders (Name={dummy_name}, amount=${monthly_charges}) and polish the tone based on category. Output ONLY the final message.
    """

    # 5. Generate Message
    if req.use_llm and client:
        final_message = call_openai_llm(system_instruction, user_prompt)
        model_name = "gpt-4"
    else:
        # Fallback logic if LLM is disabled or key missing
        final_message = template_to_use.format(
            name=dummy_name, 
            amount=monthly_charges, 
            due_date=due_date
        ) + f" (Generated via Rule-Engine for {category})"
        model_name = "rule-based-fallback"

    # 6. Log Auditing
    log_id = str(uuid.uuid4())
    audit_record = {
        "timestamp": datetime.datetime.now().isoformat(),
        "log_id": log_id,
        "customer_id": req.customer_id,
        "category": category,
        "risk_score": risk_score,
        "prompt_template": template_to_use,
        "final_output": final_message,
        "model": model_name
    }
    log_transaction(audit_record)

    return GenerateResponse(
        customer_id=req.customer_id,
        category=category,
        risk_score=float(risk_score),
        message=final_message,
        model_used=model_name,
        log_id=log_id
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)