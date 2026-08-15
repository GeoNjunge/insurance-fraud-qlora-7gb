import json

ENHANCED_FILE = "swahili_fraud_dataset1_enhanced.json"
TARGET_TOTAL = 2500

with open(ENHANCED_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

current_total = len(data)
dist_counts = {}
lang_counts = {}

for row in data:
    d = row.get("distribution", "UNKNOWN")
    dist_counts[d] = dist_counts.get(d, 0) + 1

    l = row.get("audit_meta", {}).get("detected_language", "UNKNOWN")
    lang_counts[l] = lang_counts.get(l, 0) + 1

print(f"Total Audited: {current_total} / {TARGET_TOTAL}")
print("Distributions:", dist_counts)
print("Languages:    ", lang_counts)