import json
import sys

def strip_audit_meta(input_file, output_file=None):
    if output_file is None:
        output_file = input_file

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    cleaned_count = 0
    for record in data:
        if "audit_meta" in record:
            del record["audit_meta"]
            cleaned_count += 1

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"✅ Cleaned {cleaned_count} records. Output written to '{output_file}'.")

if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "swahili_fraud_dataset1_enhanced.json"
    strip_audit_meta(target)