import json
import os
import random
import signal
import sys
import time
from dotenv import load_dotenv
from google import genai
from groq import Groq

load_dotenv()

INPUT_FILE = "swahili_fraud_dataset1.json"
OUTPUT_FILE = "swahili_fraud_dataset1_enhanced.json"
STATE_FILE = "dataset_audit_state.json"
TEMP_OUTPUT_FILE = "swahili_fraud_dataset1_enhanced.json.tmp"

# ==========================================
# CANCELLATION & SIGNAL HANDLING
# ==========================================
shutdown_requested = False


def request_shutdown(signum, frame):
    global shutdown_requested
    sig_name = "SIGINT (Ctrl+C)" if signum == signal.SIGINT else "SIGTERM"
    print(
        f"\n⚠️ {sig_name} received. Safely stopping audit after current"
        " record...",
        flush=True,
    )
    shutdown_requested = True


signal.signal(signal.SIGINT, request_shutdown)
signal.signal(signal.SIGTERM, request_shutdown)


# ==========================================
# API KEYS & PROVIDER POOL
# ==========================================
def collect_env_keys(prefix):
    keys = []
    for key, value in sorted(os.environ.items()):
        if key.startswith(prefix) and value.strip():
            keys.append(value.strip())
    return keys


GROQ_KEYS = collect_env_keys("GROQ_API_KEY")
GEMINI_KEYS = collect_env_keys("GEMINI_API_KEY")

GROQ_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"]
GEMINI_MODEL = "gemini-2.5-flash"

providers = []

for idx, key in enumerate(GROQ_KEYS, start=1):
    client = Groq(api_key=key)
    for model in GROQ_MODELS:
        providers.append({
            "type": "groq",
            "name": f"Groq Key #{idx}",
            "client": client,
            "model": model,
        })

for idx, key in enumerate(GEMINI_KEYS, start=1):
    client = genai.Client(api_key=key)
    providers.append({
        "type": "gemini",
        "name": f"Gemini Key #{idx}",
        "client": client,
        "model": GEMINI_MODEL,
    })

if not providers:
    raise ValueError("No valid API keys found in environment.")

print(
    f"Loaded {len(GROQ_KEYS)} Groq key(s) and {len(GEMINI_KEYS)} Gemini key(s).",
    flush=True,
)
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
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,  # Strict precision
                    response_format={"type": "json_object"},
                )
                current_provider_idx += 1
                return (
                    completion.choices[0].message.content,
                    f"{p['name']} ({p['model']})",
                )

            elif p["type"] == "gemini":
                response = p["client"].models.generate_content(
                    model=p["model"],
                    contents=(
                        f"{system_prompt}\n\n{user_prompt}\n\nIMPORTANT:"
                        " Return valid JSON only."
                    ),
                )
                current_provider_idx += 1
                return response.text, f"{p['name']} ({p['model']})"

        except Exception as e:
            err_msg = str(e).lower()
            if "403" in err_msg or "suspended" in err_msg:
                providers.pop(current_provider_idx)
                continue
            elif "429" in err_msg or "rate" in err_msg:
                current_provider_idx += 1
                attempts += 1
                time.sleep(1)
                continue
            else:
                current_provider_idx += 1
                attempts += 1
                time.sleep(1)
                continue

    raise Exception("All active providers in the pool failed or hit rate limits.")


# ==========================================
# PROMPTS & INSTRUCTIONS (LANGUAGE LOCKED)
# ==========================================
SYSTEM_PROMPT = """You are a Lead AI Dataset Auditor and Quality Engineer specializing in healthcare claims fraud synthetic data.
Your sole goal is to inspect claim records for format compliance, clinical integrity, and fraud logic correctness.

CRITICAL LANGUAGE PRESERVATION RULE:
DO NOT TRANSLATE OR CHANGE THE ORIGINAL LANGUAGE OF THE RECORD.
- If the original record is in Swahili, KEEP IT IN SWAHILI.
- If the original record is in English, KEEP IT IN ENGLISH.
- If the original record is Code-Switched, KEEP IT CODE-SWITCHED.
- NEVER switch the language of the record under any circumstances.

You must respond ONLY with a valid JSON object matching the requested schema."""

AUDIT_USER_TEMPLATE = """You are auditing a healthcare fraud synthetic dataset.

### RECORD TO AUDIT
Record ID: {record_id}
Target Distribution: {target_distribution}
Raw Text Content:
\"\"\"
{record_text}
\"\"\"

### CRITERIA TO AUDIT:
1. STRICT LANGUAGE LOCK: Preserve the primary language used in the raw record (Swahili, English, or Code-Switched). DO NOT TRANSLATE.
2. FORMAT CHECK: Must contain [METADATA], [CLAIM_DATA], clinical notes section, [ANALYSIS_INSTRUCTION], and ### VERDICT.
3. CLINICAL & GENDER LOGIC: Check that clinical note agrees with gender and diagnosis (e.g., obstetric/gynecology strictly FEMALE).
4. FRAUD LOGIC VALIDATION:
   - HARD_FRAUD: Must have a clear, undeniable mismatch between diagnosis and treatment/notes, or date/amount anomaly. Risk MUST be High.
   - PURE_LEGITIMATE: Must be completely consistent. Risk MUST be Low.
   - MESSY_HONEST: May have minor administrative noise or typos, but logically legitimate. Risk MUST be Low.

### INSTRUCTIONS:
- If the record is valid, return the original text unchanged in `enhanced_text`.
- If there are structural, logical, or formatting errors, correct ONLY those errors while maintaining the ORIGINAL language.
- Return a JSON object matching this schema:

{{
  "is_valid": true/false,
  "detected_language": "PURE_SWAHILI" | "PURE_ENGLISH" | "CODE_SWITCHED_HYBRID",
  "issues_found": ["List of issues found, if any"],
  "action_taken": "PASSED" | "CORRECTED_FORMAT" | "CORRECTED_LOGIC",
  "enhanced_text": "Full string of original or corrected text record"
}}
"""


# ==========================================
# STATE & DATASET MANAGEMENT
# ==========================================
def load_json_file(file_path, default):
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Could not read {file_path}: {e}", flush=True)
    return default


def save_atomic(data, target_file, temp_file):
    with open(temp_file, "w", encoding="utf-8") as tf:
        json.dump(data, tf, ensure_ascii=False, indent=2)
    os.replace(temp_file, target_file)


# ==========================================
# MAIN AUDIT LOOP
# ==========================================
raw_dataset = load_json_file(INPUT_FILE, [])
enhanced_dataset = load_json_file(OUTPUT_FILE, [])
state_log = load_json_file(
    STATE_FILE,
    {
        "total_processed": 0,
        "distribution_counts": {
            "PURE_LEGITIMATE": 0,
            "HARD_FRAUD": 0,
            "MESSY_HONEST": 0,
        },
        "language_counts": {
            "PURE_SWAHILI": 0,
            "PURE_ENGLISH": 0,
            "CODE_SWITCHED_HYBRID": 0,
        },
        "recent_issues": [],
        "audited_ids": [],
    },
)

audited_ids_set = set(state_log.get("audited_ids", []))

print(f"Loaded {len(raw_dataset)} raw records.", flush=True)
print(f"Already audited {len(audited_ids_set)} records. Resuming...", flush=True)

for idx, record in enumerate(raw_dataset, start=1):
    if shutdown_requested:
        print("Shutdown request detected. Stopping audit safely.")
        break

    rec_id = record.get("id")
    if rec_id in audited_ids_set:
        continue

    dist = record.get("distribution", "UNKNOWN")
    text = record.get("text", "")

    user_prompt = AUDIT_USER_TEMPLATE.format(
        record_id=rec_id, target_distribution=dist, record_text=text
    )

    try:
        raw_response, provider_info = generate_with_round_robin(
            SYSTEM_PROMPT, user_prompt
        )

        clean_json_str = (
            raw_response.strip().strip("```json").strip("```").strip()
        )
        audit_res = json.loads(clean_json_str)

        # Update State
        state_log["total_processed"] += 1
        state_log["distribution_counts"][dist] = (
            state_log["distribution_counts"].get(dist, 0) + 1
        )

        lang = audit_res.get("detected_language", "PURE_SWAHILI")
        state_log["language_counts"][lang] = (
            state_log["language_counts"].get(lang, 0) + 1
        )

        issues = audit_res.get("issues_found", [])
        if issues:
            state_log["recent_issues"].extend(issues)

        # Store enhanced record
        enhanced_record = {
            "id": rec_id,
            "distribution": dist,
            "text": audit_res.get("enhanced_text", text),
            "audit_meta": {
                "action_taken": audit_res.get("action_taken", "PASSED"),
                "detected_language": lang,
                "issues": issues,
                "audited_by": provider_info,
            },
        }

        enhanced_dataset.append(enhanced_record)
        state_log["audited_ids"].append(rec_id)
        audited_ids_set.add(rec_id)

        # Save atomically
        save_atomic(enhanced_dataset, OUTPUT_FILE, TEMP_OUTPUT_FILE)
        save_atomic(state_log, STATE_FILE, "state_log.tmp")

        action = audit_res.get("action_taken", "PASSED")
        print(
            f"[{idx}/{len(raw_dataset)}] Record {rec_id} | Distribution:"
            f" {dist} | Status: {action} | Lang: {lang} | Provider:"
            f" {provider_info}",
            flush=True,
        )

        time.sleep(1.0)

    except Exception as e:
        print(f"❌ Error auditing record {rec_id}: {e}", flush=True)
        break

print(
    f"\nAudit completed/paused. Total audited: {len(enhanced_dataset)}"
    " records.",
    flush=True,
)
print(
    f"State saved to '{STATE_FILE}'. Enhanced dataset saved to '{OUTPUT_FILE}'.",
    flush=True,
)