import json

raw_file = "swahili_fraud_dataset1.json"
enhanced_file = "swahili_fraud_dataset1_enhanced.json"

with open(raw_file, "r", encoding="utf-8") as f:
    raw_data = {item["id"]: item["text"] for item in json.load(f)}

with open(enhanced_file, "r", encoding="utf-8") as f:
    enhanced_data = json.load(f)

fixed_count = 0
for record in enhanced_data:
    rec_id = record.get("id")
    # If text is empty or missing, restore from raw dataset
    if not record.get("text", "").strip():
        record["text"] = raw_data.get(rec_id, "")
        fixed_count += 1

with open(enhanced_file, "w", encoding="utf-8") as f:
    json.dump(enhanced_data, f, ensure_ascii=False, indent=2)

print(f"Done! Repaired {fixed_count} records with empty text in {enhanced_file}.")