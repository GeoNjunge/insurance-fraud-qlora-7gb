import json
import re

INPUT_FILE = "train_sft.json"
OUTPUT_FILE = "train_sft_cleaned.json"

# Define standard price benchmarks (KES) per condition
BASE_TARIFFS = {
    "Emergency C-Section": 240000,
    "Appendectomy Surgery": 110000,
    "Prostate Surgery": 180000,
    "Femur Fracture Cast": 75000,
    "Severe Malaria IV Treatment": 45000
}

SOFTWARE_WHITELIST = ["HOSPITAL_EMR_SYSTEM", "PDF_PRINTER_DRIVER", "ORIGINAL_SCANNER_SOFTWARE"]
SOFTWARE_BLACKLIST = ["GRAPHICS_DESIGN_SUITE", "PHOTO_EDITING_SOFTWARE"]

def clean_and_realign_record(record):
    instruction = record["instruction"]
    lang = record.get("language", "en")
    
    # --- 1. EXTRACT INPUT FIELDS FROM INSTRUCTION ---
    creation_date = re.search(r"CREATION_DATE:\s*([\d-]+)", instruction)
    mod_date = re.search(r"MODIFICATION_DATE:\s*([\d-]+)", instruction)
    software = re.search(r"AUTHOR_SOFTWARE:\s*([^\n]+)", instruction)
    gender = re.search(r"PATIENT_GENDER:\s*([^\n]+)", instruction)
    diagnosis = re.search(r"CLAIMED_DIAGNOSIS:\s*([^\n]+)", instruction)
    payment = re.search(r"REQUESTED_PAYMENT:\s*KES\s*([\d,]+)", instruction)
    notes = re.search(r"\[CLINIC_NOTES\]\n(.*?)\n\n\[ANALYSIS_INSTRUCTION\]", instruction, re.DOTALL)

    c_date = creation_date.group(1).strip() if creation_date else ""
    m_date = mod_date.group(1).strip() if mod_date else ""
    sw_tool = software.group(1).strip() if software else ""
    p_gender = gender.group(1).strip() if gender else ""
    p_diag = diagnosis.group(1).strip() if diagnosis else ""
    p_notes = notes.group(1).strip() if notes else ""
    
    pay_val = 0
    if payment:
        pay_val = int(payment.group(1).replace(",", "").strip())

    # --- 2. RE-DETERMINE TRUE ANOMALIES BASED ON STRICT RULES ---
    detected_anomalies = []

    # Rule A: Date Anomaly (Modified before created)
    if c_date and m_date and m_date < c_date:
        detected_anomalies.append("DATE_ANOMALY")

    # Rule B: Software Anomaly
    if sw_tool in SOFTWARE_BLACKLIST:
        detected_anomalies.append("SOFTWARE_ANOMALY")

    # Rule C: Cost Anomaly (Only if price is > 1.8x base tariff)
    base_price = BASE_TARIFFS.get(p_diag, 100000)
    if pay_val > base_price * 1.8:
        detected_anomalies.append("COST_ANOMALY")

    # Rule D: Gender Mismatch
    if p_diag == "Emergency C-Section" and p_gender == "MALE":
        detected_anomalies.append("GENDER_MISMATCH")
    elif p_diag == "Prostate Surgery" and p_gender == "FEMALE":
        detected_anomalies.append("GENDER_MISMATCH")

    # Rule E: Procedure Mismatch (Check clinical notes vs claimed procedure)
    fraud_indicators = ["120/80", "gesii", "ges", "mchubuko", "indigestion", "skin consultation", "ngozi"]
    if any(indicator in p_notes.lower() for indicator in fraud_indicators):
        detected_anomalies.append("PROCEDURE_MISMATCH")

    detected_anomalies = sorted(list(set(detected_anomalies)))
    risk_level = "High" if len(detected_anomalies) > 0 else "Low"

    # --- 3. RECONSTRUCT PROFESSIONAL REASONING TEXT ---
    if lang == "sw":
        if risk_level == "Low":
            reasoning = (
                f"Madai yanaonyesha ulinganifu kamili na nyaraka za matibabu zilizowasilishwa. "
                f"Gharama ya KES {pay_val:,} inalingana na viwango vya kawaida vya {p_diag}. "
                f"Hakuna hitilafu yoyote iliyobainishwa."
            )
        else:
            anomalies_str = ", ".join(detected_anomalies)
            reasoning = f"Madai yameainishwa kuwa na hatari kubwa (High Risk) kutokana na hitilafu zifuatazo: {anomalies_str}. "
            if "COST_ANOMALY" in detected_anomalies:
                reasoning += f"Kiwango cha malipo cha KES {pay_val:,} kinazidi kwa kiasi kikubwa tarifu ya kawaida. "
            if "PROCEDURE_MISMATCH" in detected_anomalies:
                reasoning += "Maelezo ya kliniki hayaoani na upasuaji uliodaiwa. "
            if "SOFTWARE_ANOMALY" in detected_anomalies:
                reasoning += f"Programu iliyotumika ({sw_tool}) si mfumo rasmi wa EMR. "
            if "DATE_ANOMALY" in detected_anomalies:
                reasoning += "Tarehe ya marekebisho ni kabla ya tarehe ya kuundwa kwa stakabadhi. "
            if "GENDER_MISMATCH" in detected_anomalies:
                reasoning += f"Jinsia ya mgonjwa ({p_gender}) haioani na matibabu ya {p_diag}. "
    else:
        if risk_level == "Low":
            reasoning = (
                f"The claim presents consistent clinical documentation aligned with the billed procedure. "
                f"The requested payment of KES {pay_val:,} matches standard reimbursement rates for {p_diag}. "
                f"No anomalies detected."
            )
        else:
            anomalies_str = ", ".join(detected_anomalies)
            reasoning = f"The claim is assessed as High Risk due to the following detected anomalies: {anomalies_str}. "
            if "COST_ANOMALY" in detected_anomalies:
                reasoning += f"The requested amount of KES {pay_val:,} significantly exceeds standard tariff bounds. "
            if "PROCEDURE_MISMATCH" in detected_anomalies:
                reasoning += "Clinical notes describe services unaligned with the claimed major procedure. "
            if "SOFTWARE_ANOMALY" in detected_anomalies:
                reasoning += f"Authoring software ({sw_tool}) indicates document manipulation outside approved EMR tools. "
            if "DATE_ANOMALY" in detected_anomalies:
                reasoning += "Modification date precedes creation date, indicating backdated record tampering. "
            if "GENDER_MISMATCH" in detected_anomalies:
                reasoning += f"Patient gender ({p_gender}) is clinically incompatible with {p_diag}. "

    # --- 4. FORMAT CLEAN OUTPUT ---
    new_output = (
        f"[ANALYSIS]\n"
        f"- DETECTED_ANOMALIES: {json.dumps(detected_anomalies)}\n"
        f"- REASONING: {reasoning.strip()}\n"
        f"- RISK_LEVEL: {risk_level}"
    )

    record["output"] = new_output
    record["quadrant"] = "TN" if risk_level == "Low" else "TP"
    return record

# --- MAIN EXECUTION LOOP ---
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    dataset = json.load(f)

cleaned_dataset = [clean_and_realign_record(rec) for rec in dataset]

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(cleaned_dataset, f, ensure_ascii=False, indent=2)

print(f"Successfully cleaned {len(cleaned_dataset)} records.")
print(f"Cleaned dataset saved to: {OUTPUT_FILE}")