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

OUTPUT_FILE = "sft_swahili_english_fraud_dataset.json"
TEMP_FILE = "sft_swahili_english_fraud_dataset.json.tmp"
TOTAL_RECORDS_WANTED = 2500

# ==========================================
# CANCELLATION & SIGNAL HANDLING
# ==========================================
shutdown_requested = False

def request_shutdown(signum, frame):
    global shutdown_requested
    sig_name = "SIGINT (Ctrl+C)" if signum == signal.SIGINT else "SIGTERM (Process Terminated)"
    print(f"\n⚠️ {sig_name} received. Gracefully shutting down after current record...")
    shutdown_requested = True

signal.signal(signal.SIGINT, request_shutdown)
signal.signal(signal.SIGTERM, request_shutdown)

# ==========================================
# API KEY LOADING & ROUND-ROBIN POOL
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
    raise ValueError("No API keys found. Set GROQ_API_KEY_1... or GEMINI_API_KEY_1... in your .env file.")

print(f"Loaded {len(GROQ_KEYS)} Groq key(s) and {len(GEMINI_KEYS)} Gemini key(s).")
print(f"Total active provider combinations: {len(providers)}", flush=True)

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
                response = p["client"].models.generate_content(
                    model=p["model"],
                    contents=f"{system_prompt}\n\n{user_prompt}"
                )
                current_provider_idx += 1
                return response.text, f"{p['name']} ({p['model']})"

        except Exception as e:
            err_msg = str(e).lower()
            if "403" in err_msg or "suspended" in err_msg or "permission_denied" in err_msg:
                print(f"❌ Permanent error on {p['name']} [{p['model']}]. Removing provider.")
                providers.pop(current_provider_idx)
                continue
            elif "429" in err_msg or "rate" in err_msg or "quota" in err_msg:
                print(f"⚠️ {p['name']} [{p['model']}] Rate limit hit. Rotating...")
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

    raise Exception("All active API providers in the pool failed or exhausted rate limits.")

# ==========================================
# DATA GENERATION TEMPLATES & CONFIGS
# ==========================================
ALL_SOFTWARE = [
    "HOSPITAL_EMR_SYSTEM", "PDF_PRINTER_DRIVER", 
    "ORIGINAL_SCANNER_SOFTWARE", "GRAPHICS_DESIGN_SUITE", 
    "PHOTO_EDITING_SOFTWARE"
]

CLINICAL_PROFILES = [
    {
        "diag": "Emergency C-Section", "pay": 240000, "gender": "FEMALE",
        "fraud_notes_en": "Patient presented for routine hypertension checkup. BP 120/80. No procedure performed.",
        "fraud_notes_sw": "Mgonjwa alikuja kupima shinikizo la damu. Presha ilikuwa 120/80. Hakuna matatizo mengine yaliyopatikana.",
        "legit_notes_en": "Patient admitted with obstructed labor and fetal distress. Emergency C-section performed successfully under spinal anesthesia. Mother and child stable.",
        "legit_notes_sw": "Mgonjwa alilazwa wodi ya wazazi akiwa na uchungu wa uzazi uliokwama na mapigo ya moyo wa mtoto kupungua. Upasuaji wa dharura wa C-section ulifanyika kwa mafanikio. Mama na mtoto wako salama."
    },
    {
        "diag": "Appendectomy Surgery", "pay": 110000, "gender": "ANY",
        "fraud_notes_en": "Patient complained of mild indigestion. Prescribed antacids and discharged.",
        "fraud_notes_sw": "Mgonjwa alilalamika maumivu mepesi ya tumbo kutokana na gesi. Alipewa dawa za kutuliza gesi na kuruhusiwa kwenda nyumbani.",
        "legit_notes_en": "Patient presented with acute right lower quadrant abdominal pain and fever. Positive McBurney sign. Emergency open appendectomy conducted.",
        "legit_notes_sw": "Mgonjwa alipata maumivu makali ya tumbo sehemu ya chini ya kuume na homa. Upasuaji wa dharura wa kutoa kidole tumbo (appendectomy) ulifanyika kwa mafanikio."
    },
    {
        "diag": "Prostate Surgery", "pay": 180000, "gender": "MALE",
        "fraud_notes_en": "Patient requested blood pressure screening. Normal findings.",
        "fraud_notes_sw": "Mgonjwa alikuja kufanya vipimo vya kawaida vya afya. Hakuna matibabu ya upasuaji yaliyofanyika.",
        "legit_notes_en": "Patient presented with severe urinary retention and elevated PSA. Transurethral resection of the prostate (TURP) executed without complications.",
        "legit_notes_sw": "Mgonjwa alilazwa akiwa na tatizo la kushindwa kukojoa na kiwango cha juu cha PSA. Upasuaji wa kibofu cha mkojo (TURP) ulifanyika bila shida."
    },
    {
        "diag": "Femur Fracture Cast", "pay": 75000, "gender": "ANY",
        "fraud_notes_en": "Patient treated for minor superficial skin abrasion on arm.",
        "fraud_notes_sw": "Mgonjwa alipata mchubuko mdogo kwenye mkono. Alipakwa dawa na kuruhusiwa.",
        "legit_notes_en": "Patient involved in motor accident. X-ray confirmed closed fracture of left femur shaft. Closed reduction performed and full leg P.O.P. cast applied.",
        "legit_notes_sw": "Mgonjwa alipata ajali na kulazwa. Kipimo cha X-ray kilithibitisha mvunjiko wa mfupa wa paja la kushoto. Mfupa ulirudishwa na kuwekwa plaster cast ya P.O.P."
    },
    {
        "diag": "Severe Malaria IV Treatment", "pay": 45000, "gender": "ANY",
        "fraud_notes_en": "Patient requested cosmetic skin consultation. Malaria test negative.",
        "fraud_notes_sw": "Mgonjwa alikuja kwa ushauri wa afya ya ngozi. Kipimo cha malaria kilionyesha HANA maambukizi (Negative). Hakuna sindano iliyotolewa.",
        "legit_notes_en": "Patient admitted with high fever (39.8C), chills, and confusion. Blood smear positive for Plasmodium falciparum. Commenced IV Artesunate treatment protocol.",
        "legit_notes_sw": "Mgonjwa alilazwa akiwa na homa kali (39.8C) na kutetemeka. Kipimo cha damu kilihifadhi maambukizi ya Malaria. Tiba ya IV Artesunate ilianza mara moja."
    }
]

SYSTEM_PROMPT = "You are a professional East African health insurance fraud auditor generating structured dataset records."

USER_PROMPT_TEMPLATE = """Generate the requested analysis section for this healthcare claim. Output valid JSON with two fields: "instruction" and "output".

Instruction content to encapsulate:
### CLAIM SUBMISSION REPORT
[METADATA]
- CREATION_DATE: {creation_date}
- MODIFICATION_DATE: {mod_date}
- AUTHOR_SOFTWARE: {software}
[CLAIM_DATA]
- PATIENT_GENDER: {patient_gender}
- CLAIMED_DIAGNOSIS: {diagnosis}
- REQUESTED_PAYMENT: KES {payment:,}/=
[CLINIC_NOTES]
{clinic_notes}

[ANALYSIS_INSTRUCTION]
{analysis_prompt}

Output format expected:
[ANALYSIS]
- DETECTED_ANOMALIES: {detected_anomalies}
- REASONING: {reasoning_text}
- RISK_LEVEL: {risk_level}

Respond ONLY with JSON matching:
{{"instruction": "...", "output": "..."}}"""

def save_dataset_atomically(data):
    with open(TEMP_FILE, "w", encoding="utf-8") as tf:
        json.dump(data, tf, ensure_ascii=False, indent=2)
    os.replace(TEMP_FILE, OUTPUT_FILE)

dataset = []
completed_ids = set()

if os.path.exists(OUTPUT_FILE):
    try:
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            dataset = json.load(f)
            completed_ids = {item["id"] for item in dataset if "id" in item}
    except Exception as e:
        print(f"Warning: Could not read existing output file: {e}. Starting clean.")
        dataset = []

print(f"Resuming process. {len(dataset)}/{TOTAL_RECORDS_WANTED} records generated.", flush=True)

try:
    for i in range(TOTAL_RECORDS_WANTED):
        if shutdown_requested:
            print("Stopping pipeline loop.")
            break

        record_id = f"claim_{i+1:04d}"
        if record_id in completed_ids:
            continue

        lang = random.choice(["en", "sw"])
        roll = random.random()
        
        # Quadrant distribution logic
        if roll < 0.50:
            quadrant = "TN"
            risk_level = "Low"
            anomalies = []
        elif roll < 0.85:
            quadrant = "TP"
            risk_level = "High"
            anomalies = random.sample(
                ["DATE_ANOMALY", "SOFTWARE_ANOMALY", "COST_ANOMALY", "PROCEDURE_MISMATCH", "GENDER_MISMATCH"],
                k=random.randint(1, 3)
            )
        elif roll < 0.92:
            quadrant = "FP"
            risk_level = "High"
            anomalies = ["SOFTWARE_ANOMALY"]
        else:
            quadrant = "FN"
            risk_level = "Low"
            anomalies = []

        profile = random.choice(CLINICAL_PROFILES)
        gender = profile["gender"] if profile["gender"] != "ANY" else random.choice(["MALE", "FEMALE"])

        # Construct specific trigger conditions based on selected anomalies
        software = random.choice(["GRAPHICS_DESIGN_SUITE", "PHOTO_EDITING_SOFTWARE"]) if "SOFTWARE_ANOMALY" in anomalies else random.choice(["HOSPITAL_EMR_SYSTEM", "PDF_PRINTER_DRIVER", "ORIGINAL_SCANNER_SOFTWARE"])

        base_date = datetime(2026, random.randint(1, 6), random.randint(1, 28))
        c_date = base_date.strftime("%Y-%m-%d")
        if "DATE_ANOMALY" in anomalies:
            m_date = (base_date - timedelta(days=random.randint(2, 10))).strftime("%Y-%m-%d")
        else:
            m_date = (base_date + timedelta(days=random.randint(0, 4))).strftime("%Y-%m-%d")

        if "COST_ANOMALY" in anomalies:
            payment = profile["pay"] * random.randint(3, 6)
        else:
            payment = profile["pay"] + random.randint(-2000, 5000)

        if "GENDER_MISMATCH" in anomalies:
            gender = "MALE" if profile["diag"] in ["Emergency C-Section"] else "FEMALE"

        if "PROCEDURE_MISMATCH" in anomalies:
            notes = profile["fraud_notes_sw"] if lang == "sw" else profile["fraud_notes_en"]
        else:
            notes = profile["legit_notes_sw"] if lang == "sw" else profile["legit_notes_en"]

        analysis_prompt = (
            "Tathmini data ya madai na maelezo ya matibabu hapo juu. Bainisha makosa (anomalies), toa maelezo, na uweke kiwango cha hatari (risk level)."
            if lang == "sw"
            else "Analyze the claim data and clinical notes above. Identify detected anomalies, provide reasoning, and set the risk level."
        )

        reasoning_ins = f"Write professional audit reasoning in {'Swahili' if lang == 'sw' else 'English'} explaining why RISK_LEVEL is {risk_level} based strictly on detected anomalies: {anomalies}."

        formatted_user = USER_PROMPT_TEMPLATE.format(
            creation_date=c_date, mod_date=m_date, software=software,
            patient_gender=gender, diagnosis=profile["diag"], payment=payment,
            clinic_notes=notes, analysis_prompt=analysis_prompt,
            detected_anomalies=json.dumps(anomalies), reasoning_text=reasoning_ins,
            risk_level=risk_level
        )

        try:
            raw_response, used_provider = generate_with_round_robin(SYSTEM_PROMPT, formatted_user)
            
            # Clean JSON fences if model returns markdown block
            clean_res = raw_response.strip()
            if clean_res.startswith("```json"):
                clean_res = clean_res[7:]
            if clean_res.endswith("```"):
                clean_res = clean_res[:-3]
                
            parsed = json.loads(clean_res.strip())
            
            record = {
                "id": record_id,
                "language": lang,
                "quadrant": quadrant,
                "instruction": parsed["instruction"],
                "output": parsed["output"]
            }

            dataset.append(record)
            completed_ids.add(record_id)
            save_dataset_atomically(dataset)

            print(f"Row {len(dataset)}/{TOTAL_RECORDS_WANTED} [{quadrant}] Saved | Source: {used_provider}", flush=True)

            if shutdown_requested:
                break

            time.sleep(1.2)

        except Exception as e:
            print(f"Generation error on row {i+1}: {e}")
            time.sleep(2)
            continue

finally:
    save_dataset_atomically(dataset)
    print(f"Script terminated cleanly. Total saved records: {len(dataset)}")