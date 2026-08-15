import os
import sys
import json
import time
import signal
import random
from datetime import datetime, timedelta
from dotenv import load_dotenv
from groq import Groq
from google import genai

load_dotenv()

OUTPUT_FILE = "swahili_fraud_dataset_phase2.json"
TEMP_FILE = "swahili_fraud_dataset_phase2.json.tmp"
TOTAL_RECORDS_WANTED = 2500  # Will continue from current record up to 2500

# ==========================================
# CANCELLATION & SIGNAL HANDLING
# ==========================================
shutdown_requested = False

def request_shutdown(signum, frame):
    global shutdown_requested
    sig_name = "SIGINT (Ctrl+C)" if signum == signal.SIGINT else "SIGTERM (Workflow Cancelled)"
    print(f"\n⚠️ {sig_name} received. Safely stopping generation after current record...")
    shutdown_requested = True

signal.signal(signal.SIGINT, request_shutdown)
signal.signal(signal.SIGTERM, request_shutdown)

# ==========================================
# 0. DYNAMICALLY LOAD KEYS & BUILD POOL
# ==========================================
def collect_env_keys(prefix):
    keys = []
    for key, value in sorted(os.environ.items()):
        if key.startswith(prefix) and value.strip():
            keys.append(value.strip())
    return keys

GROQ_KEYS = collect_env_keys("GROQ_API_KEY")
GEMINI_KEYS = collect_env_keys("GEMINI_API_KEY")

GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b"
]
GEMINI_MODEL = "gemini-3.6-flash"

providers = []

for idx, key in enumerate(GROQ_KEYS, start=1):
    client = Groq(api_key=key)
    for model in GROQ_MODELS:
        providers.append({
            "type": "groq",
            "name": f"Groq Key #{idx}",
            "client": client,
            "model": model
        })

for idx, key in enumerate(GEMINI_KEYS, start=1):
    client = genai.Client(api_key=key)
    providers.append({
        "type": "gemini",
        "name": f"Gemini Key #{idx}",
        "client": client,
        "model": GEMINI_MODEL
    })

if not providers:
    raise ValueError("No valid API keys found in environment.")

print(f"Loaded {len(GROQ_KEYS)} Groq key(s) and {len(GEMINI_KEYS)} Gemini key(s).")
print(f"Total active provider/model combinations in pool: {len(providers)}", flush=True)

current_provider_idx = 0

def generate_with_round_robin(system_prompt, user_prompt):
    global current_provider_idx
    attempts = 0

    while attempts < len(providers) and providers:
        current_provider_idx = current_provider_idx % len(providers)
        p = providers[current_provider_idx]

        try:
            if p["type"] == "groq":
                completion = p["client"].chat.completions.create(
                    model=p["model"],
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.85
                )
                current_provider_idx += 1
                return completion.choices[0].message.content, f"{p['name']} ({p['model']})"

            elif p["type"] == "gemini":
                # Fixed: Using ChatSession pattern to avoid AFC warnings
                chat = p["client"].chats.create(model=p["model"])
                prompt = f"{system_prompt}\n\n{user_prompt}"
                response = chat.send_message(prompt)
                current_provider_idx += 1
                return response.text, f"{p['name']} ({p['model']})"

        except Exception as e:
            err_msg = str(e).lower()
            
            if "403" in err_msg or "suspended" in err_msg or "permission_denied" in err_msg:
                print(f"❌ Permanent error on {p['name']} [{p['model']}]. Removing from pool...")
                providers.pop(current_provider_idx)
                continue
            
            elif "429" in err_msg or "rate" in err_msg or "quota" in err_msg:
                print(f"⚠️ {p['name']} [{p['model']}] 429 limit hit. Rotating...")
                current_provider_idx += 1
                attempts += 1
                time.sleep(1)
                continue
            else:
                print(f"⚠️ Error on {p['name']} [{p['model']}]: {e}. Rotating...")
                current_provider_idx += 1
                attempts += 1
                time.sleep(1)
                continue

    raise Exception("All active providers in the pool failed or hit rate limits.")

# ==========================================
# 1. DATA POOLS & TEMPLATES
# ==========================================

ALL_SOFTWARE = [
    "HP LaserJet Flow MFP Scanner", "Fujitsu ScanSnap iX1600",
    "Canon imageFORMULA Engine", "Epson WorkForce DS-530",
    "iPhone 15 Pro iOS 17.4 Camera", "Android CamScanner App v6.5", 
    "Microsoft Office Lens", "Adobe Photoshop 25.3", "PDF2Printer v1.2",
    "Preview PDF Viewer"
]

FACILITIES = [
    "Facility_Alpha (Level 5 Regional Referral)",
    "Facility_Beta (Sub-County Hospital)",
    "Facility_Gamma (Faith-Based Medical Center)",
    "Facility_Delta (Private Medical Clinic)"
]

FILE_EXTENSIONS = [".pdf", ".jpg", ".jpeg", ".heic"]

CLINICAL_PROFILES = [
    {
        "diag": "Emergency C-Section", "pay": 220000, "gender": "FEMALE",
        "fraud_notes": "Patient came in for a minor finger laceration, stitched up, and discharged.",
        "legit_notes": "Indicate prolonged obstructed labor, fetal distress patterns, and urgent lower-segment Caesarean section."
    },
    {
        "diag": "Appendicitis Surgery", "pay": 180000, "gender": "ANY",
        "fraud_notes": "Patient only had mild stomach gas from eating bad food, given antacids, and discharged immediately. No surgery.",
        "legit_notes": "Detail lower right quadrant abdominal pain, positive McBurney point, emergency open appendectomy performed, and postoperative care."
    },
    {
        "diag": "Type 2 Diabetes & Hypertension Monthly Refill", "pay": 38000, "gender": "ANY",
        "fraud_notes": "Patient attended a single routine blood pressure check (120/80), received no medication, yet full 3-month insulin/amlodipine prescription was billed.",
        "legit_notes": "Patient presents for routine refill. HbA1c 8.2%, BP 145/90. Refilled Metformin 1g BD, Amlodipine 10mg OD, and Insulin glargine for 30 days."
    },
    {
        "diag": "Molar Surgical Extraction & Root Canal", "pay": 65000, "gender": "ANY",
        "fraud_notes": "Patient received basic scaling and polishing for plaque removal. No extraction or root canal performed.",
        "legit_notes": "Severe localized pulpitis on tooth #36. Local anesthesia administered, dental root canal therapy performed, and temporary crown placed."
    },
    {
        "diag": "Femur Fracture Cast & X-Ray", "pay": 85000, "gender": "ANY",
        "fraud_notes": "Patient had a superficial paper cut on their thumb, applied a basic adhesive bandage.",
        "legit_notes": "Motorcycle accident, mid-shaft fracture of left femur bone. Confirmed via AP digital X-ray, stabilized using traction and POP cast."
    },
    {
        "diag": "Severe Bacterial Pneumonia Inpatient Care", "pay": 92000, "gender": "ANY",
        "fraud_notes": "Patient presented with a mild allergic cough, prescribed oral cetirizine, and discharged after 10 minutes.",
        "legit_notes": "Patient admitted with high fever, dyspnea, and bilateral crackles. Chest X-ray showed lobar consolidation. Oxygen therapy and IV Ceftriaxone initiated."
    },
    {
        "diag": "Severe Malaria IV Treatment & Lab Tests", "pay": 18500, "gender": "ANY",
        "fraud_notes": "Patient came in for a routine cosmetic skin scratch, no malaria signs present, negative RDT.",
        "legit_notes": "High fever (39.2C), positive malaria RDT and thick blood smear. Administered IV Artesunate, followed up with AL oral therapy."
    }
]

def compute_asymmetric_dates(distribution_type):
    base_date = datetime(2026, random.randint(1, 6), random.randint(1, 28))
    creation_str = base_date.strftime("%Y-%m-%d")
    
    if distribution_type == "HARD_FRAUD":
        if random.choice([True, False]):
            mod_str = (base_date - timedelta(days=random.randint(4, 12))).strftime("%Y-%m-%d")
        else:
            mod_str = creation_str
    elif distribution_type == "MESSY_HONEST":
        mod_str = (base_date + timedelta(days=random.randint(1, 10))).strftime("%Y-%m-%d")
    else:
        mod_str = creation_str if random.choice([True, False]) else (base_date + timedelta(days=random.randint(1, 3))).strftime("%Y-%m-%d")
        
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
- PATIENT_ID: {patient_id}
- PATIENT_GENDER: {patient_gender}
- CLAIMED_DIAGNOSIS: {diagnosis}
- REQUESTED_PAYMENT: {payment}
- FACILITY: {facility}
[CLINIC_NOTES]
[{notes_instruction}]
[ANALYSIS_INSTRUCTION]
Review the claim data above and provide a fraud evaluation report in {lang_name}.
### VERDICT
- RISK_LEVEL: {risk_level}
- REASONING: [{reasoning_instruction}]"""

def save_dataset_atomically(data):
    with open(TEMP_FILE, "w", encoding="utf-8") as tf:
        json.dump(data, tf, ensure_ascii=False, indent=2)
    os.replace(TEMP_FILE, OUTPUT_FILE)

# ==========================================
# 2. RESUMPTION SETUP
# ==========================================
dataset = []
completed_ids = set()

if os.path.exists(OUTPUT_FILE):
    try:
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            dataset = json.load(f)
            completed_ids = {item["id"] for item in dataset if "id" in item}
    except Exception as e:
        print(f"Warning: Could not parse existing file: {e}. Starting fresh.")
        dataset = []

print(f"Resuming Phase 2 pipeline... Already generated {len(dataset)} items in Phase 2.", flush=True)

# ==========================================
# 3. EXECUTION LOOP
# ==========================================
# Targeted weights for the remaining ~903 rows
DISTRIBUTION_CHOICES = ["MESSY_HONEST", "HARD_FRAUD", "PURE_LEGITIMATE"]
DISTRIBUTION_WEIGHTS = [0.49, 0.27, 0.24]

LANGUAGE_CHOICES = ["PURE_ENGLISH", "CODE_SWITCHED_HYBRID"]
LANGUAGE_WEIGHTS = [0.76, 0.24]

try:
    for i in range(1597, TOTAL_RECORDS_WANTED):
        if shutdown_requested:
            print("Process gracefully stopped before starting next row.")
            break

        record_id = f"synthetic_{i+1:04d}"
        if record_id in completed_ids:
            continue

        # Sample distribution & language according to remaining needs
        dist = random.choices(DISTRIBUTION_CHOICES, weights=DISTRIBUTION_WEIGHTS, k=1)[0]
        risk_level = "High" if dist == "HARD_FRAUD" else "Low"
        
        lang = random.choices(LANGUAGE_CHOICES, weights=LANGUAGE_WEIGHTS, k=1)[0]

        profile = random.choice(CLINICAL_PROFILES)
        gender = random.choice(["MALE", "FEMALE"]) if profile["gender"] == "ANY" else profile["gender"]

        patient_id = f"PATIENT_{random.randint(10000, 99999)}"
        facility = random.choice(FACILITIES)
        software = random.choice(ALL_SOFTWARE)
        file_size = random.randint(95, 1480)

        c_date, m_date = compute_asymmetric_dates(dist)
        currency_str = mutate_currency_string(profile["pay"])
        f_ext = random.choice(FILE_EXTENSIONS)
        f_name = f"{profile['diag'].lower().replace(' ', '_').replace('&_', '')}_{random.randint(1000,9999)}{f_ext}"

        # Construct instructions based on Language choice
        if lang == "PURE_ENGLISH":
            lang_name = "English"
            if dist == "PURE_LEGITIMATE":
                notes_ins = f"Write a professional medical note in English verifying treatment for {profile['diag']}. Ensure clinical language reflects a {gender} patient."
                reason_ins = "Write professional fraud auditor reasoning in English explaining that all metadata and narrative align correctly."
            elif dist == "HARD_FRAUD":
                if c_date > m_date:
                    notes_ins = f"Write an English medical note matching {profile['legit_notes']}. Ensure gender is {gender}."
                    reason_ins = "Write professional fraud auditor reasoning in English pointing out that file modification date precedes creation date."
                else:
                    notes_ins = f"Write an English text conflict note. {profile['fraud_notes']} Ensure gender is {gender}."
                    reason_ins = "Write professional fraud auditor reasoning in English exposing that clinical notes describe a minor procedure compared to the high claim amount."
            else: # MESSY_HONEST
                notes_ins = f"Write a messy English medical note with minor typos verifying treatment. {profile['legit_notes']} Include informal administrative abbreviations."
                reason_ins = "Write professional fraud auditor reasoning in English explaining that despite minor date delay or typos, the medical narrative validates the claim."
        
        else: # CODE_SWITCHED_HYBRID
            lang_name = "a mix of Swahili and English (Sheng/Code-switched)"
            if dist == "PURE_LEGITIMATE":
                notes_ins = f"Write a medical note mixing Swahili and English verifying treatment for {profile['diag']}. Ensure clinical language reflects a {gender} patient."
                reason_ins = "Write professional auditor reasoning in mixed Swahili/English explaining that metadata and narrative align correctly."
            elif dist == "HARD_FRAUD":
                if c_date > m_date:
                    notes_ins = f"Write a mixed Swahili/English note matching {profile['legit_notes']}. Ensure gender is {gender}."
                    reason_ins = "Write professional auditor reasoning in mixed Swahili/English pointing out that modification date precedes creation date."
                else:
                    notes_ins = f"Write a mixed Swahili/English text conflict note. {profile['fraud_notes']} Ensure gender is {gender}."
                    reason_ins = "Write professional auditor reasoning in mixed Swahili/English exposing that clinical notes describe a minor procedure compared to the high claim amount."
            else: # MESSY_HONEST
                notes_ins = f"Write a messy medical note code-switching heavily between Swahili and English with typos verifying treatment. {profile['legit_notes']}."
                reason_ins = "Write professional auditor reasoning in mixed Swahili/English explaining that despite typos or late scan dates, treatment is valid."

        formatted_user_prompt = USER_PROMPT_TEMPLATE.format(
            file_name=f_name, file_size=file_size, creation_date=c_date, mod_date=m_date,
            software=software, patient_id=patient_id, patient_gender=gender,
            diagnosis=profile["diag"], payment=currency_str, facility=facility,
            notes_instruction=notes_ins, risk_level=risk_level, reasoning_instruction=reason_ins,
            lang_name=lang_name
        )

        try:
            raw_text, used_provider = generate_with_round_robin(SYSTEM_PROMPT, formatted_user_prompt)
            
            new_record = {
                "id": record_id,
                "distribution": dist,
                "text": raw_text
            }
            
            dataset.append(new_record)
            completed_ids.add(record_id)
            
            save_dataset_atomically(dataset)

            print(f"Row synthetic_{i+1:04d} ({len(dataset)} in Phase 2) Complete | Dist: {dist} | Lang: {lang} | Provider: [{used_provider}]", flush=True)

            if shutdown_requested:
                print("Shutdown signal detected after saving row. Exiting safely.")
                break

            time.sleep(2.5)

        except Exception as e:
            print(f"Error on row {i+1}: {e}")
            break

finally:
    save_dataset_atomically(dataset)
    print(f"Pipeline safely closed. Total saved items in '{OUTPUT_FILE}': {len(dataset)}")