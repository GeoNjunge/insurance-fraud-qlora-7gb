import os
import json
import time
import random
from datetime import datetime, timedelta
from dotenv import load_dotenv
from groq import Groq
from google import genai

load_dotenv()

PATCH_FILE = "sft_patch_dataset.json"
TARGET_NEW_SAMPLES = 500  # Number of balanced new samples to create

# Collect API Keys from .env
def collect_env_keys(prefix):
    return [v.strip() for k, v in sorted(os.environ.items()) if k.startswith(prefix) and v.strip()]

GROQ_KEYS = collect_env_keys("GROQ_API_KEY")
GEMINI_KEYS = collect_env_keys("GEMINI_API_KEY")

providers = []
for idx, key in enumerate(GROQ_KEYS, start=1):
    c = Groq(api_key=key)
    for model in ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"]:
        providers.append({"type": "groq", "name": f"Groq #{idx}", "client": c, "model": model})

for idx, key in enumerate(GEMINI_KEYS, start=1):
    c = genai.Client(api_key=key)
    providers.append({"type": "gemini", "name": f"Gemini #{idx}", "client": c, "model": "gemini-2.5-flash"})

curr_p_idx = 0

def call_llm(system_prompt, user_prompt):
    global curr_p_idx
    for _ in range(len(providers)):
        curr_p_idx = curr_p_idx % len(providers)
        p = providers[curr_p_idx]
        try:
            if p["type"] == "groq":
                res = p["client"].chat.completions.create(
                    model=p["model"],
                    messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                    temperature=0.7
                )
                curr_p_idx += 1
                return res.choices[0].message.content
            elif p["type"] == "gemini":
                res = p["client"].models.generate_content(
                    model=p["model"], contents=f"{system_prompt}\n\n{user_prompt}"
                )
                curr_p_idx += 1
                return res.text
        except Exception:
            curr_p_idx += 1
            time.sleep(1)
            continue
    raise Exception("All API keys failed.")

# Profiles with strictly matched standard tariffs
CLINICAL_BENCHMARKS = [
    {
        "diag": "Emergency C-Section", "standard_pay": 240000, "gender": "FEMALE",
        "legit_en": "Patient admitted with obstructed labor and fetal distress. Emergency C-section performed successfully under spinal anesthesia. Mother and child stable.",
        "legit_sw": "Mgonjwa alilazwa wodi ya wazazi akiwa na uchungu wa uzazi uliokwama. Upasuaji wa dharura wa C-section ulifanyika kwa mafanikio.",
        "fraud_en": "Patient presented for routine hypertension checkup. BP 120/80. No procedure performed.",
        "fraud_sw": "Mgonjwa alikuja kupima shinikizo la damu. Presha ilikuwa 120/80. Hakuna matatizo mengine yaliyopatikana."
    },
    {
        "diag": "Appendectomy Surgery", "standard_pay": 110000, "gender": "ANY",
        "legit_en": "Patient presented with acute right lower quadrant abdominal pain and fever. Positive McBurney sign. Emergency open appendectomy conducted.",
        "legit_sw": "Mgonjwa alipata maumivu makali ya tumbo sehemu ya chini ya kuume na homa. Upasuaji wa dharura wa kutoa kidole tumbo ulifanyika.",
        "fraud_en": "Patient complained of mild indigestion. Prescribed antacids and discharged.",
        "fraud_sw": "Mgonjwa alilalamika maumivu mepesi ya tumbo. Alipewa dawa za kutuliza gesi na kuruhusiwa."
    },
    {
        "diag": "Severe Malaria IV Treatment", "standard_pay": 45000, "gender": "ANY",
        "legit_en": "Patient admitted with high fever (39.8C) and chills. Blood smear positive for Plasmodium falciparum. Commenced IV Artesunate treatment protocol.",
        "legit_sw": "Mgonjwa alilazwa akiwa na homa kali (39.8C). Kipimo cha damu kilihifadhi maambukizi ya Malaria. Tiba ya IV Artesunate ilianza mara moja.",
        "fraud_en": "Patient requested cosmetic skin consultation. Malaria test negative.",
        "fraud_sw": "Mgonjwa alikuja kwa ushauri wa afya ya ngozi. Kipimo cha malaria kilionyesha HANA maambukizi (Negative)."
    }
]

SYSTEM_PROMPT = "You are an expert health insurance audit dataset generator. Output strict JSON only."

USER_TEMPLATE = """Generate a health insurance audit record.

Requirements:
- Language: {lang}
- Target Anomalies: {anomalies}
- Risk Level: {risk}

Claim Context:
- Creation Date: {c_date}
- Mod Date: {m_date}
- Software: {software}
- Gender: {gender}
- Diagnosis: {diag}
- Payment: KES {payment:,}/=
- Notes: {notes}

Respond strictly with valid JSON in this exact structure:
{{
  "instruction": "### CLAIM SUBMISSION REPORT\\n[METADATA]\\n- CREATION_DATE: {c_date}\\n- MODIFICATION_DATE: {m_date}\\n- AUTHOR_SOFTWARE: {software}\\n[CLAIM_DATA]\\n- PATIENT_GENDER: {gender}\\n- CLAIMED_DIAGNOSIS: {diag}\\n- REQUESTED_PAYMENT: KES {payment:,}/=\\n[CLINIC_NOTES]\\n{notes}\\n\\n[ANALYSIS_INSTRUCTION]\\n{analysis_inst}",
  "output": "[ANALYSIS]\\n- DETECTED_ANOMALIES: {anomalies_json}\\n- REASONING: <Write detailed audit reasoning strictly in {lang_name} matching {anomalies}>\\n- RISK_LEVEL: {risk}"
}}"""

patch_dataset = []

for i in range(TARGET_NEW_SAMPLES):
    lang = random.choice(["en", "sw"])
    prof = random.choice(CLINICAL_BENCHMARKS)
    gender = prof["gender"] if prof["gender"] != "ANY" else random.choice(["MALE", "FEMALE"])
    
    # Force single-anomaly or specific combinations to fill gaps
    scenario = random.choice(["PURE_PROCEDURE_MISMATCH", "PURE_SOFTWARE", "PURE_DATE", "PURE_LEGIT", "MULTI_NO_COST"])
    
    anomalies = []
    c_date = "2026-04-10"
    m_date = "2026-04-12"
    software = "HOSPITAL_EMR_SYSTEM"
    payment = prof["standard_pay"] + random.randint(-2000, 3000) # Normal tariff
    notes = prof["legit_sw"] if lang == "sw" else prof["legit_en"]

    if scenario == "PURE_PROCEDURE_MISMATCH":
        anomalies = ["PROCEDURE_MISMATCH"]
        notes = prof["fraud_sw"] if lang == "sw" else prof["fraud_en"]
    elif scenario == "PURE_SOFTWARE":
        anomalies = ["SOFTWARE_ANOMALY"]
        software = "PHOTO_EDITING_SOFTWARE"
    elif scenario == "PURE_DATE":
        anomalies = ["DATE_ANOMALY"]
        m_date = "2026-04-01" # Modified before creation
    elif scenario == "MULTI_NO_COST":
        anomalies = ["PROCEDURE_MISMATCH", "SOFTWARE_ANOMALY"]
        notes = prof["fraud_sw"] if lang == "sw" else prof["fraud_en"]
        software = "GRAPHICS_DESIGN_SUITE"
    
    risk = "High" if len(anomalies) > 0 else "Low"
    analysis_inst = (
        "Tathmini data ya madai na maelezo ya matibabu hapo juu. Bainisha makosa (anomalies), toa maelezo, na uweke kiwango cha hatari (risk level)."
        if lang == "sw"
        else "Analyze the claim data and clinical notes above. Identify detected anomalies, provide reasoning, and set the risk level."
    )

    prompt = USER_TEMPLATE.format(
        lang=lang,
        lang_name="Swahili" if lang == "sw" else "English",
        anomalies=anomalies,
        anomalies_json=json.dumps(anomalies),
        risk=risk,
        c_date=c_date,
        m_date=m_date,
        software=software,
        gender=gender,
        diag=prof["diag"],
        payment=payment,
        notes=notes,
        analysis_inst=analysis_inst
    )

    try:
        raw = call_llm(SYSTEM_PROMPT, prompt)
        clean = raw.strip().replace("```json", "").replace("```", "")
        parsed = json.loads(clean)
        parsed["language"] = lang
        patch_dataset.append(parsed)
        print(f"Generated patch sample {len(patch_dataset)}/{TARGET_NEW_SAMPLES} [{scenario}] ({lang})")
    except Exception as e:
        print(f"Error generating sample: {e}")
        continue

with open(PATCH_FILE, "w", encoding="utf-8") as f:
    json.dump(patch_dataset, f, ensure_ascii=False, indent=2)

print(f"\nPatch dataset saved to {PATCH_FILE}. Merge this with your clean records.")