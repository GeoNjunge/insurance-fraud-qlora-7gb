import json

def clean_dataset_tp_tn_only(input_file: str, output_cleaned: str, output_removed: str):
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    cleaned_data = []
    removed_data = []
    
    stats = {
        "filtered_fp": 0,
        "filtered_fn": 0,
        "truncated": 0,
        "invalid_quadrant": 0
    }
    
    for item in data:
        quadrant = str(item.get("quadrant", "")).upper().strip()
        output = str(item.get("output", "")).strip()
        reasons = []
        
        # 1. Filter out non-TP / non-TN quadrants
        if quadrant in ["FP", "FALSE_POSITIVE"]:
            reasons.append("Filtered Quadrant: False Positive (FP)")
            stats["filtered_fp"] += 1
        elif quadrant in ["FN", "FALSE_NEGATIVE"]:
            reasons.append("Filtered Quadrant: False Negative (FN)")
            stats["filtered_fn"] += 1
        elif quadrant not in ["TP", "TN", "TRUE_POSITIVE", "TRUE_NEGATIVE"]:
            reasons.append(f"Invalid Quadrant Label: {quadrant}")
            stats["invalid_quadrant"] += 1

        # 2. Filter out truncated/incomplete outputs even if labeled TP/TN
        if not reasons:
            if not output.endswith("}") and "RISK_LEVEL:" not in output:
                reasons.append("Truncated/Incomplete Output")
                stats["truncated"] += 1

        # Route item
        if reasons:
            item["filtering_reasons"] = reasons
            removed_data.append(item)
        else:
            cleaned_data.append(item)

    # Save outputs
    with open(output_cleaned, "w", encoding="utf-8") as f:
        json.dump(cleaned_data, f, indent=2, ensure_ascii=False)
        
    with open(output_removed, "w", encoding="utf-8") as f:
        json.dump(removed_data, f, indent=2, ensure_ascii=False)
        
    print("--- TP/TN Cleaning Report ---")
    print(f"Total Initial Samples: {len(data)}")
    print(f"Total Saved for Training (TP + TN): {len(cleaned_data)}")
    print(f"Total Filtered Out: {len(removed_data)}")
    print("Filter Breakdown:")
    print(f"  - False Positives (FP) Removed: {stats['filtered_fp']}")
    print(f"  - False Negatives (FN) Removed: {stats['filtered_fn']}")
    print(f"  - Truncated Outputs Removed: {stats['truncated']}")
    print(f"  - Invalid/Unlabeled Quadrants: {stats['invalid_quadrant']}")

if __name__ == "__main__":
    clean_dataset_tp_tn_only(
        input_file="sft_swahili_english_fraud_dataset.json",
        output_cleaned="claims_train_tp_tn.json",
        output_removed="claims_filtered_audit.json"
    )