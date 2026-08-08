import os
import json
import time
import random
import itertools
from datetime import datetime, timedelta
from dotenv import load_dotenv
from groq import Groq
from google import genai

load_dotenv()

OUTPUT_FILE = "swahili_fraud_dataset1.json"
TOTAL_RECORDS_WANTED = 2000

# ==========================================
# 0. DYNAMICALLY LOAD KEYS & BUILD ROUND-ROBIN POOL
# ==========================================
def collect_env_keys(prefix):
    """Collects all environment variables matching the given prefix."""
    keys = []
    for key, value in sorted(os.environ.items()):
        if key.startswith(prefix) and value.strip():
            keys.append(value.strip())
    return keys

GROQ_KEYS = collect_env_keys("GROQ_API_KEY")
GEMINI_KEYS = collect_env_keys("GEMINI_API_KEY")

GROQ_MODELS = [
    "llama-3.3-70b-versatile",     # Standard high-capacity model
    "openai/gpt-oss-120b"          # Heavy reasoning model
]
GEMINI_MODEL = "gemini-3.6-flash"  # Standard current production model

providers = []

# Build Groq providers across all available keys and models
for idx, key in enumerate(GROQ_KEYS, start=1):
    client = Groq(api_key=key)
    for model in GROQ_MODELS:
        providers.append({
            "type": "groq",
            "name": f"Groq Key #{idx}",
            "client": client,
            "model": model
        })

# Build Gemini providers across all available keys
for idx, key in enumerate(GEMINI_KEYS, start=1):
    client = genai.Client(api_key=key)
    providers.append({
        "type": "gemini",
        "name": f"Gemini Key #{idx}",
        "client": client,
        "model": GEMINI_MODEL
    })

if not providers:
    raise ValueError("No API keys found in environment. Please set GROQ_API_KEY_* or GEMINI_API_KEY_* variables.")

print(f"Loaded {len(GROQ_KEYS)} Groq key(s) and {len(GEMINI_KEYS)} Gemini key(s).")
print(f"Total active provider/model combinations in pool: {len(providers)}", flush=True)

# Infinite Round-Robin Iterator
provider_pool = itertools.cycle(providers)

def generate_with_round_robin(system_prompt, user_prompt):
    """Cycles through the provider pool sequentially to balance load evenly across all keys."""
    for _ in range(len(providers)):
        p = next(provider_pool)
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
                return completion.choices[0].message.content, f"{p['name']} ({p['model']})"

            elif p["type"] == "gemini":
                response = p["client"].models.generate_content(
                    model=p["model"],
                    contents=f"{system_prompt}\n\n{user_prompt}"
                )
                return response.text, f"{p['name']} ({p['model']})"

        except Exception as e:
            err_msg = str(e).lower()
            if "429" in err_msg or "rate" in err_msg or "quota" in err_msg:
                print(f"⚠️ {p['name']} [{p['model']}] 429 limit hit. Rotating to next key in pool...")
                time.sleep(1)
                continue
            else:
                print(f"⚠️ Error on {p['name']} [{p['model']}]: {e}. Rotating...")
                continue

    raise Exception("All providers in the pool hit rate limits or encountered errors.")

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
# 2. RESUMPTION & INCREMENTAL PERSISTENCE SETUP
# ==========================================
dataset = []
completed_ids = set()

if os.path.exists(OUTPUT_FILE):
    try:
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            dataset = json.load(f)
            completed_ids = {item["id"] for item in dataset if "id" in item}
    except Exception as e:
        print(f"Warning: Could not parse existing dataset file: {e}. Starting fresh.")
        dataset = []

start_count = len(dataset)
print(f"Resuming pipeline... Already generated {start_count}/{TOTAL_RECORDS_WANTED} records.", flush=True)

# ==========================================
# 3. EXECUTION LOOP
# ==========================================
for i in range(TOTAL_RECORDS_WANTED):
    record_id = f"synthetic_{i+1:04d}"
    if record_id in completed_ids:
        continue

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
        raw_text, used_provider = generate_with_round_robin(SYSTEM_PROMPT, formatted_user_prompt)
        
        new_record = {
            "id": record_id,
            "distribution": dist,
            "text": raw_text
        }
        
        dataset.append(new_record)
        completed_ids.add(record_id)
        
        # Immediate disk persistence
        with open(OUTPUT_FILE, "w", encoding="utf-8") as data_file:
            json.dump(dataset, data_file, ensure_ascii=False, indent=2)

        print(f"Row {len(dataset)}/{TOTAL_RECORDS_WANTED} Complete | Provider: [{used_provider}]", flush=True)

        # 1.5-second pause keeps key rotation smooth without hitting per-minute token buckets
        time.sleep(1.5)

    except Exception as e:
        print(f"Error on row {i+1}: {e}")
        break

print(f"Pipeline finished. Total saved items in '{OUTPUT_FILE}': {len(dataset)}")