import os
import json
import time
import random
from datetime import datetime, timedelta
from dotenv import load_dotenv
from groq import Groq
from google import genai

load_dotenv()

# ==========================================
# 0. DYNAMICALLY LOAD ALL KEYS FROM ENV
# ==========================================
def collect_env_keys(prefix):
    """Collects all environment variables starting with prefix."""
    keys = []
    # Collect matching keys regardless of exact index gaps
    for key, value in sorted(os.environ.items()):
        if key.startswith(prefix) and value.strip():
            keys.append(value.strip())
    return keys

GROQ_KEYS = collect_env_keys("GROQ_API_KEY")
GEMINI_KEYS = collect_env_keys("GEMINI_API_KEY")

# Large models prioritized for instructional quality
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b"
]
# Valid production Gemini string
GEMINI_MODEL = "gemini-3.5-flash"

TOTAL_RECORDS_WANTED = 2000

print(f"Loaded {len(GROQ_KEYS)} Groq key(s) and {len(GEMINI_KEYS)} Gemini key(s).", flush=True)
# ==========================================
# 1. DATA POOLS & TEMPLATES
# ==========================================
NAMES = [
    "Juma Kapuya", "Zuhura Juma", "Kwame Osei", "Chinedu Okafor", "Fatuma Mwangi",
    "Emmanuel Kiprop", "Mwajuma Ali", "Baraka Mende", "Amina Diop", "Koffi Mensah"
]
HOSPITALS = [
    "Aga Khan Hospital Kisumu", "Mombasa Medical Relief", "Kenyatta National Hospital",
    "St. Mary's Mission Hospital", "Ladnan Hospital", "Nanyuki Cottage Hospital"
]
SAFE_SOFTWARE = [
    "HP LaserJet Flow MFP Scanner", "Fujitsu ScanSnap iX1600",
    "Canon imageFORMULA Engine", "Epson WorkForce DS-530"
]
MOBILE_SOFTWARE = [
    "iPhone 15 Pro iOS 17.4 Camera", "Android CamScanner App v6.5", "Microsoft Office Lens"
]
FILE_EXTENSIONS = [".pdf", ".jpg", ".jpeg", ".heic"]

CLINICAL_PROFILES = [
    {
        "diag": "Appendicitis Surgery", "pay": 180000,
        "fraud_notes": "Write that patient only had mild stomach gas from eating bad food, given antacids, and discharged immediately. No surgery.",
        "legit_notes": "Detail lower right quadrant abdominal pain, positive McBurney point, emergency open appendectomy performed, and postoperative care."
    },
    {
        "diag": "Malaria IV Treatment & Lab Tests", "pay": 9500,
        "fraud_notes": "Write that patient came in for a routine cosmetic checkup or basic skin scratch, no malaria signs present.",
        "legit_notes": "State high fever, positive malaria pan-test, administered IV Artesunate, scheduled for medical follow-up."
    },
    {
        "diag": "Emergency C-Section", "pay": 220000,
        "fraud_notes": "Write that the patient came in for a minor finger laceration, stitched up, and discharged.",
        "legit_notes": "Indicate prolonged obstructed labor, fetal distress patterns, and urgent lower-segment Caesarean section."
    },
    {
        "diag": "Typhoid Fever Treatment", "pay": 45000,
        "fraud_notes": "Patient had mild heat exhaustion from walking outside, given oral hydration salts and sent home immediately.",
        "legit_notes": "Sustained high step-ladder fever, abdominal rose spots. Widal test positive. Administered intravenous Ceftriaxone."
    },
    {
        "diag": "Femur Fracture Cast & X-Ray", "pay": 85000,
        "fraud_notes": "Patient had a superficial paper cut on their thumb, applied a basic adhesive bandage.",
        "legit_notes": "Motorcycle accident, mid-shaft fracture of left femur bone. Confirmed via AP digital X-ray, stabilized using traction."
    }
]

def compute_asymmetric_dates(distribution_type):
    base_date = datetime(2026, random.randint(1, 6), random.randint(1, 28))
    creation_str = base_date.strftime("%Y-%m-%d")
    if distribution_type == "HARD_FRAUD":
        mod_str = (base_date - timedelta(days=random.randint(4, 12))).strftime("%Y-%m-%d")
    elif distribution_type == "MESSY_HONEST":
        mod_str = (base_date + timedelta(days=random.randint(3, 7))).strftime("%Y-%m-%d")
    else:
        mod_str = creation_str
    return creation_str, mod_str

def mutate_currency_string(amount):
    return random.choice([f"{amount:,} KES", f"KES {amount:,}/=", f"{amount:,} shillings", f"Ksh {amount:,}"])

SYSTEM_PROMPT = "You are a professional East African health insurance fraud investigator writing clean dataset training records."

USER_PROMPT_TEMPLATE = """Generate a dataset entry matching this structure exactly. Do not add conversational text.
### CLAIM SUBMISSION REPORT
[METADATA]
- FILE_NAME: {file_name}
- FILE_SIZE_KB: {file_size}
- CREATION_DATE: {creation_date}
- MODIFICATION_DATE: {mod_date}
- AUTHOR_SOFTWARE: {software}
[CLAIM_DATA]
- PATIENT_NAME: {patient_name}
- CLAIMED_DIAGNOSIS: {diagnosis}
- REQUESTED_PAYMENT: {payment}
- FACILITY: {facility}
[CLINIC_NOTES_SWAHILI]
[Write a realistic medical clinic note in Swahili about patient {patient_name}.
{notes_instruction}]
[ANALYSIS_INSTRUCTION]
Kagua data hapo juu na utoe tathmini ya ulaghai.
### VERDICT
- RISK_LEVEL: {risk_level}
- REASONING: [Write professional fraud auditor reasoning in Swahili. Do not copy previous phrases. {reasoning_instruction}]"""

# ==========================================
# 2. MULTI-ACCOUNT MULTI-MODEL DISPATCHER
# ==========================================
def generate_with_tiered_fallback(system_prompt, user_prompt):
    # Tier 1: Loop through Groq Accounts & Large Models
    for g_idx, g_key in enumerate(GROQ_KEYS):
        client = Groq(api_key=g_key)
        for model in GROQ_MODELS:
            try:
                completion = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.85
                )
                return completion.choices[0].message.content, f"Groq Key #{g_idx+1} ({model})"
            except Exception as e:
                err_msg = str(e).lower()
                # If rate limited, trigger a 10s cooldown to keep high-yield pace
                if "429" in err_msg or "rate" in err_msg:
                    print(f"⚠️ Groq Key #{g_idx+1} [{model}] 429 rate limit hit. Cooling down 10s...")
                    time.sleep(10)
                continue

    # Tier 2: Loop through Gemini Fallback Accounts
    for m_idx, m_key in enumerate(GEMINI_KEYS):
        try:
            client = genai.Client(api_key=m_key)
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=f"{system_prompt}\n\n{user_prompt}"
            )
            return response.text, f"Gemini Key #{m_idx+1} ({GEMINI_MODEL})"
        except Exception as e:
            err_msg = str(e).lower()
            if "429" in err_msg or "rate" in err_msg:
                print(f"⚠️ Gemini Key #{m_idx+1} 429 rate limit hit. Cooling down 10s...")
                time.sleep(10)
            continue

    raise Exception("All provided Groq and Gemini API keys/models hit quota limits.")

# ==========================================
# 3. EXECUTION LOOP
# ==========================================
dataset = []

# Load existing data if appending in GitHub Actions
if os.path.exists("swahili_fraud_dataset1.json"):
    try:
        with open("swahili_fraud_dataset1.json", "r", encoding="utf-8") as f:
            dataset = json.load(f)
    except Exception:
        dataset = []

start_idx = len(dataset)
print(f"Starting pipeline. Existing records: {start_idx}. Target: {TOTAL_RECORDS_WANTED}", flush=True)

for i in range(start_idx, TOTAL_RECORDS_WANTED):
    roll = random.random()
    if roll < 0.40:
        dist, risk_level = "PURE_LEGITIMATE", "Low"
    elif roll < 0.80:
        dist, risk_level = "HARD_FRAUD", "High"
    else:
        dist, risk_level = "MESSY_HONEST", "Low"

    patient = random.choice(NAMES)
    profile = random.choice(CLINICAL_PROFILES)
    facility = random.choice(HOSPITALS)
    file_size = random.randint(95, 1480)
    
    c_date, m_date = compute_asymmetric_dates(dist)
    currency_str = mutate_currency_string(profile["pay"])
    f_ext = random.choice(FILE_EXTENSIONS)
    f_name = f"{profile['diag'].lower().replace(' ', '_').replace('&_', '')}_{random.randint(1000,9999)}{f_ext}"

    if dist == "PURE_LEGITIMATE":
        software = random.choice(SAFE_SOFTWARE)
        notes_ins = f"Write a natural medical note in Swahili verifying that the patient was diagnosed and treated for {profile['diag']}."
        reason_ins = "Explain that all digital file properties line up correctly, and the narrative confirms the claim."
    elif dist == "HARD_FRAUD":
        software = "Adobe Photoshop 25.3"
        if random.choice([True, False]):
            notes_ins = f"Write a note matching {profile['legit_notes']}. The fraud will be exposed solely by the backdated modification date metadata."
            reason_ins = "Point out that although the Swahili text aligns, the modification date precedes the creation date."
        else:
            notes_ins = f"Write a text conflict note. {profile['fraud_notes']}"
            reason_ins = f"Expose fraud by emphasizing the Swahili notes describe a minor issue, contradicting the claim."
    else:
        software = random.choice(MOBILE_SOFTWARE)
        notes_ins = f"Write a messy Swahili medical note with minor typos verifying treatment. {profile['legit_notes']}. Mix in English terms."
        reason_ins = "Explain that despite a late modification date from a mobile scan, the narrative confirms the legitimate treatment."

    formatted_user_prompt = USER_PROMPT_TEMPLATE.format(
        file_name=f_name, file_size=file_size, creation_date=c_date, mod_date=m_date,
        software=software, patient_name=patient, diagnosis=profile["diag"],
        payment=currency_str, facility=facility, notes_instruction=notes_ins,
        risk_level=risk_level, reasoning_instruction=reason_ins
    )

    try:
        raw_text, used_provider = generate_with_tiered_fallback(SYSTEM_PROMPT, formatted_user_prompt)
        dataset.append({
            "id": f"synthetic_{i+1:04d}",
            "distribution": dist,
            "text": raw_text
        })
        print(f"Row {i+1}/{TOTAL_RECORDS_WANTED} Complete | Provider: [{used_provider}]", flush=True)

        # Save progress incrementally every 10 records
        if len(dataset) % 10 == 0:
            with open("swahili_fraud_dataset1.json", "w", encoding="utf-8") as data_file:
                json.dump(dataset, data_file, ensure_ascii=False, indent=2)
                
        time.sleep(1.0)
    except Exception as e:
        print(f"Stop on row {i+1}: {e}")
        break

# Final save
with open("swahili_fraud_dataset1.json", "w", encoding="utf-8") as data_file:
    json.dump(dataset, data_file, ensure_ascii=False, indent=2)

print(f"Saved {len(dataset)} items to 'swahili_fraud_dataset1.json'")