import json
import os
import random
import signal
import time
from datetime import datetime, timedelta
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

OUTPUT_FILE = "structured_swahili_english_fraud_dataset.json"
TEMP_FILE = "structured_swahili_english_fraud_dataset.json.tmp"
TOTAL_RECORDS_WANTED = 2400  # Exactly divisible across 2 languages * 4 quadrants

shutdown_requested = False


def request_shutdown(signum, frame):
  global shutdown_requested
  print("\n Graceful shutdown requested. Stopping after current record...")
  shutdown_requested = True


signal.signal(signal.SIGINT, request_shutdown)
signal.signal(signal.SIGTERM, request_shutdown)


def collect_env_keys(prefix="GROQ_API_KEY"):
  return [
      v.strip()
      for k, v in sorted(os.environ.items())
      if k.startswith(prefix) and v.strip()
  ]


GROQ_KEYS = collect_env_keys()
if not GROQ_KEYS:
  raise ValueError("No GROQ_API_KEY environment variables found.")

groq_clients = [Groq(api_key=k) for k in GROQ_KEYS]
current_key_idx = 0


def get_groq_completion(system_prompt, user_prompt):
  global current_key_idx
  attempts = 0
  while attempts < len(groq_clients):
    client = groq_clients[current_key_idx % len(groq_clients)]
    try:
      res = client.chat.completions.create(
          model="llama-3.3-70b-versatile",
          messages=[
              {"role": "system", "content": system_prompt},
              {"role": "user", "content": user_prompt},
          ],
          temperature=0.6,
      )
      current_key_idx += 1
      return res.choices[0].message.content.strip()
    except Exception as e:
      print(f"Key error on index {current_key_idx}: {e}. Rotating...")
      current_key_idx += 1
      attempts += 1
      time.sleep(1)
  raise Exception("All Groq API keys failed.")


# Core Niche Medical Templates (English & Swahili)
MEDICAL_NICHES = {
    "Emergency C-Section": {
        "en_legit": (
            "Patient was admitted via maternal emergency presenting with"
            " obstructed labor and fetal distress. Emergency C-section"
            " performed successfully under spinal anesthesia. Mother and infant"
            " in stable condition post-op."
        ),
        "sw_legit": (
            "Mgonjwa alilazwa wodi ya wazazi akiwa na uchungu wa uzazi uliokwama"
            " na mapigo ya moyo wa mtoto kupungua. Upasuaji wa dharura wa"
            " C-section ulifanyika kwa mafanikio. Mama na mtoto wako salama."
        ),
        "en_fraud": (
            "Patient presented with minor paper cut on right index finger."
            " Wound cleaned, antiseptic applied, and patient discharged"
            " immediately."
        ),
        "sw_fraud": (
            "Mgonjwa alifika akiwa na mchubuko mdogo kwenye kidole cha mkono."
            " Kidole kilisafishwa, kikawekwa plaster na kuruhusiwa kuondoka."
        ),
        "allowed_genders": ["FEMALE"],
        "normal_cost": (120000, 250000),
        "minor_cost": (2000, 5000),
    },
    "Prostate Surgery": {
        "en_legit": (
            "Patient presented with severe urinary retention and elevated PSA."
            " Transurethral resection of the prostate (TURP) executed without"
            " complications. Catheter placed, post-op recovery normal."
        ),
        "sw_legit": (
            "Mgonjwa alilazwa akiwa na shida ya kukojoa na kiwango cha juu cha"
            " PSA. Upasuaji wa tezi dume (TURP) ulifanyika bila matatizo."
            " Mgonjwa anaendelea kupata nafuu."
        ),
        "en_fraud": (
            "Patient complained of mild heartburn after meals. Antacids"
            " prescribed and patient discharged home."
        ),
        "sw_fraud": (
            "Mgonjwa alilalamika kuwa na kiungulia baada ya kula. Alipewa dawa"
            " za kumeza za kiungulia na kuruhusiwa kwenda nyumbani."
        ),
        "allowed_genders": ["MALE"],
        "normal_cost": (100000, 220000),
        "minor_cost": (1500, 4000),
    },
    "Femur Fracture Cast": {
        "en_legit": (
            "Patient involved in motor accident. X-ray confirmed closed"
            " fracture of left femur shaft. Closed reduction performed and full"
            " leg P.O.P. cast applied under analgesia."
        ),
        "sw_legit": (
            "Mgonjwa alipata ajali na kulazwa. Kipimo cha X-ray kilithibitisha"
            " mvunjiko wa mfupa wa paja la kushoto. Mfupa ulirudishwa na kuwekwa"
            " plaster cast ya P.O.P."
        ),
        "en_fraud": (
            "Patient presented with mild headache. Vitals normal, systemic"
            " examination unremarkable. Prescribed paracetamol tablets."
        ),
        "sw_fraud": (
            "Mgonjwa alilalamika maumivu mepesi ya kichwa. Vipimo vilikuwa"
            " kawaida. Alipewa dawa za paracetamol na kuruhusiwa."
        ),
        "allowed_genders": ["MALE", "FEMALE"],
        "normal_cost": (45000, 95000),
        "minor_cost": (1000, 3000),
    },
    "Appendectomy Surgery": {
        "en_legit": (
            "Patient presented with acute right lower quadrant abdominal pain"
            " and fever. Positive McBurney's sign. Emergency open appendectomy"
            " conducted. Appendix successfully removed."
        ),
        "sw_legit": (
            "Mgonjwa alipata maumivu makali ya tumbo sehemu ya chini ya kuume"
            " na homa. Upasuaji wa dharura wa kutoa kidole tumbo"
            " (appendectomy) ulifanyika kwa mafanikio."
        ),
        "en_fraud": (
            "Patient presented for routine blood pressure screening. BP"
            " 120/80. No active clinical complaints."
        ),
        "sw_fraud": (
            "Mgonjwa alikuja kupima shinikizo la damu. Presha ilikuwa 120/80."
            " Hakuna matatizo mengine yaliyopatikana."
        ),
        "allowed_genders": ["MALE", "FEMALE"],
        "normal_cost": (80000, 160000),
        "minor_cost": (1500, 3500),
    },
    "Severe Malaria IV Treatment": {
        "en_legit": (
            "Patient admitted with high fever (39.8C), chills, and confusion."
            " Blood smear positive for Plasmodium falciparum. Commenced IV"
            " Artesunate treatment protocol."
        ),
        "sw_legit": (
            "Mgonjwa alilazwa akiwa na homa kali (39.8C) na kutetemeka. Kipimo"
            " cha damu kilihifadhi maambukizi ya Malaria. Tiba ya IV"
            " Artesunate ilianza mara moja."
        ),
        "en_fraud": (
            "Patient requested cosmetic skin consultation. Malaria RDT test"
            " returned negative. No IV medication administered."
        ),
        "sw_fraud": (
            "Mgonjwa alikuja kwa ushauri wa afya ya ngozi. Kipimo cha malaria"
            " kilionyesha HANA maambukizi (Negative). Hakuna sindano iliyotolewa."
        ),
        "allowed_genders": ["MALE", "FEMALE"],
        "normal_cost": (25000, 60000),
        "minor_cost": (2000, 5000),
    },
}

LEGIT_SOFTWARE = [
    "ORIGINAL_SCANNER_SOFTWARE",
    "HOSPITAL_EMR_SYSTEM",
    "PDF_PRINTER_DRIVER",
]
FRAUD_SOFTWARE = ["PHOTO_EDITING_SOFTWARE", "GRAPHICS_DESIGN_SUITE"]

# Quadrants: TP, TN, FP, FN
QUADRANTS = ["TP", "TN", "FP", "FN"]


def generate_dates(has_date_anomaly):
  base = datetime(2026, random.randint(1, 6), random.randint(1, 28))
  c_date = base.strftime("%Y-%m-%d")
  if has_date_anomaly:
    m_date = (base - timedelta(days=random.randint(3, 15))).strftime(
        "%Y-%m-%d"
    )
  else:
    m_date = (base + timedelta(days=random.randint(0, 5))).strftime("%Y-%m-%d")
  return c_date, m_date


def generate_single_sample(lang, quadrant):
  proc_name = random.choice(list(MEDICAL_NICHES.keys()))
  proc = MEDICAL_NICHES[proc_name]

  detected_tags = []

  # Determine Anomaly Triggers based on Quadrant
  if quadrant in ["TP", "FN"]:  # Anomalies exist
    # Randomly pick 1 to 3 anomalies
    possible_anomalies = [
        "GENDER_MISMATCH",
        "DATE_ANOMALY",
        "SOFTWARE_ANOMALY",
        "COST_ANOMALY",
        "PROCEDURE_MISMATCH",
    ]
    chosen_anomalies = set(
        random.sample(possible_anomalies, k=random.randint(1, 3))
    )

    # 1. Gender Mismatch
    if "GENDER_MISMATCH" in chosen_anomalies:
      if proc_name == "Emergency C-Section":
        gender = "MALE"
      elif proc_name == "Prostate Surgery":
        gender = "FEMALE"
      else:
        gender = random.choice(["MALE", "FEMALE"])
        chosen_anomalies.remove("GENDER_MISMATCH")
      if "GENDER_MISMATCH" in chosen_anomalies:
        detected_tags.append("GENDER_MISMATCH")
    else:
      gender = random.choice(proc["allowed_genders"])

    # 2. Date Anomaly
    has_date_anom = "DATE_ANOMALY" in chosen_anomalies
    c_date, m_date = generate_dates(has_date_anom)
    if has_date_anom:
      detected_tags.append("DATE_ANOMALY")

    # 3. Software Anomaly
    if "SOFTWARE_ANOMALY" in chosen_anomalies:
      sw = random.choice(FRAUD_SOFTWARE)
      detected_tags.append("SOFTWARE_ANOMALY")
    else:
      sw = random.choice(LEGIT_SOFTWARE)

    # 4. Procedure Mismatch
    if "PROCEDURE_MISMATCH" in chosen_anomalies:
      notes = (
          proc["en_fraud"] if lang == "en" else proc["sw_fraud"]
      )
      detected_tags.append("PROCEDURE_MISMATCH")
    else:
      notes = proc["en_legit"] if lang == "en" else proc["sw_legit"]

    # 5. Cost Anomaly
    if "COST_ANOMALY" in chosen_anomalies:
      if "PROCEDURE_MISMATCH" in chosen_anomalies:
        cost_val = random.randint(proc["normal_cost"][0], proc["normal_cost"][1])
      else:
        cost_val = proc["normal_cost"][1] * random.randint(2, 4)
      detected_tags.append("COST_ANOMALY")
    else:
      cost_val = random.randint(proc["normal_cost"][0], proc["normal_cost"][1])

    # If all tags got removed due to constraints, fallback
    if not detected_tags:
      detected_tags.append("DATE_ANOMALY")
      c_date, m_date = generate_dates(True)

  else:  # TN or FP (Clean input data)
    gender = random.choice(proc["allowed_genders"])
    c_date, m_date = generate_dates(False)
    sw = random.choice(LEGIT_SOFTWARE)
    notes = proc["en_legit"] if lang == "en" else proc["sw_legit"]
    cost_val = random.randint(proc["normal_cost"][0], proc["normal_cost"][1])
    detected_tags = []

  # Determine Ground Truth Target Verdict
  if quadrant == "TP":
    assigned_risk = "High"
    assigned_tags = sorted(list(set(detected_tags)))
  elif quadrant == "TN":
    assigned_risk = "Low"
    assigned_tags = []
  elif quadrant == "FP":
    assigned_risk = "High"  # Erroneously flagged High Risk despite clean input
    assigned_tags = []
  elif quadrant == "FN":
    assigned_risk = "Low"  # Erroneously passed as Low Risk despite anomalies
    assigned_tags = sorted(list(set(detected_tags)))

  # Build Input Text
  if lang == "en":
    instruction_str = "Analyze the claim data and clinical notes above. Identify detected anomalies, provide reasoning, and set the risk level."
  else:
    instruction_str = "Tathmini data ya madai na maelezo ya matibabu hapo juu. Bainisha makosa (anomalies), toa maelezo, na uweke kiwango cha hatari (risk level)."

  prompt_header = f"""### CLAIM SUBMISSION REPORT
[METADATA]
- CREATION_DATE: {c_date}
- MODIFICATION_DATE: {m_date}
- AUTHOR_SOFTWARE: {sw}
[CLAIM_DATA]
- PATIENT_GENDER: {gender}
- CLAIMED_DIAGNOSIS: {proc_name}
- REQUESTED_PAYMENT: KES {cost_val:,}/=
[CLINIC_NOTES]
{notes}

[ANALYSIS_INSTRUCTION]
{instruction_str}"""

  # LLM Call to generate exact REASONING sentence
  sys_prompt = f"You are an expert insurance auditor. Write a concise 2-sentence explanation in {'English' if lang == 'en' else 'Swahili'} justifying the verdict based on the provided data."
  usr_prompt = f"""Language: {'English' if lang == 'en' else 'Swahili'}
Assigned Risk Level: {assigned_risk}
Detected Anomaly Tags: {json.dumps(assigned_tags)}
Claim Header:
{prompt_header}

Generate ONLY the reasoning string. Do not include titles or prefixes."""

  reasoning_text = get_groq_completion(sys_prompt, usr_prompt)

  # Format Final Output Target
  target_output = f"""[ANALYSIS]
- DETECTED_ANOMALIES: {json.dumps(assigned_tags)}
- REASONING: {reasoning_text}
- RISK_LEVEL: {assigned_risk}"""

  full_text = f"{prompt_header}\n\n{target_output}"

  return {
      "language": lang,
      "quadrant": quadrant,
      "text": full_text,
  }


# Pipeline Runner
dataset = []
if os.path.exists(OUTPUT_FILE):
  try:
    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
      dataset = json.load(f)
  except Exception:
    dataset = []

print(f"Resuming generation at {len(dataset)}/{TOTAL_RECORDS_WANTED}...")

while len(dataset) < TOTAL_RECORDS_WANTED and not shutdown_requested:
  # Equal balance sampling
  lang = random.choice(["en", "sw"])
  quadrant = random.choice(QUADRANTS)

  try:
    sample = generate_single_sample(lang, quadrant)
    sample["id"] = f"claim_{len(dataset)+1:04d}"
    dataset.append(sample)

    # Save progress atomically
    with open(TEMP_FILE, "w", encoding="utf-8") as tf:
      json.dump(dataset, tf, ensure_ascii=False, indent=2)
    os.replace(TEMP_FILE, OUTPUT_FILE)

    print(f"Generated {len(dataset)}/{TOTAL_RECORDS_WANTED} [{lang.upper()} | {quadrant}]")
    time.sleep(1.0)
  except Exception as e:
    print(f"Error in record generation: {e}")
    time.sleep(2.0)

print(f"Dataset complete! Total records saved: {len(dataset)}")