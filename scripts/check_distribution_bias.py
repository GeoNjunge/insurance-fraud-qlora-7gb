import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path


DEFAULT_DATASET = "data/train_sft_patched.json"

EXPECTED_ANOMALIES = [
    "SOFTWARE_ANOMALY",
    "PROCEDURE_MISMATCH",
    "DATE_ANOMALY",
    "COST_ANOMALY",
    "GENDER_MISMATCH",
]


def percentage(count, total):
    return (count / total * 100) if total else 0.0


def detect_language(record):
    """Recover the intended language from metadata or instructions."""

    language = str(record.get("language", "")).strip().lower()

    language_map = {
        "en": "en",
        "english": "en",
        "sw": "sw",
        "swahili": "sw",
        "kiswahili": "sw",
    }

    if language in language_map:
        return language_map[language], "metadata"

    instruction = str(record.get("instruction", ""))

    analysis = instruction.split(
        "[ANALYSIS_INSTRUCTION]"
    )[-1].lower()

    swahili_indicators = [
        "tathmini",
        "bainisha",
        "kiwango cha hatari",
        "maelezo ya matibabu",
        "kiswahili",
    ]

    english_indicators = [
        "analyze",
        "analyse",
        "identify detected anomalies",
        "set the risk level",
        "assess the claim",
    ]

    if any(word in analysis for word in swahili_indicators):
        return "sw", "instruction"

    if any(word in analysis for word in english_indicators):
        return "en", "instruction"

    return "unknown", "unknown"


def normalize_risk(value):
    """Normalize supported risk labels."""

    value = str(value).strip().lower()

    risk_map = {
        "high": "High",
        "low": "Low",
        "high risk": "High",
        "low risk": "Low",
        "juu": "High",
        "chini": "Low",
    }

    return risk_map.get(value, "Unknown")


def extract_risk(record):
    """Extract risk from the output, falling back to metadata."""

    output = str(record.get("output", ""))

    match = re.search(
        r"\bRISK_LEVEL[\"']?\s*:\s*[\"']?"
        r"(High|Low|Juu|Chini)\b",
        output,
        re.IGNORECASE,
    )

    output_risk = (
        normalize_risk(match.group(1))
        if match
        else "Unknown"
    )

    metadata_risk = normalize_risk(
        record.get("RISK_LEVEL", record.get("risk_level", ""))
    )

    conflict = (
        output_risk != "Unknown"
        and metadata_risk != "Unknown"
        and output_risk != metadata_risk
    )

    if output_risk != "Unknown":
        return output_risk, "output", conflict

    if metadata_risk != "Unknown":
        return metadata_risk, "metadata", conflict

    return "Unknown", "unknown", conflict


def extract_anomalies(record):
    """Extract anomaly labels without interpreting reasoning text."""

    output = str(record.get("output", ""))

    match = re.search(
        r"\bDETECTED_ANOMALIES[\"']?\s*:\s*(\[[^\]]*\])",
        output,
        re.IGNORECASE | re.DOTALL,
    )

    if match:
        raw_list = match.group(1)

        try:
            anomalies = json.loads(raw_list)
        except json.JSONDecodeError:
            try:
                anomalies = ast.literal_eval(raw_list)
            except (ValueError, SyntaxError):
                anomalies = None

        if isinstance(anomalies, list):
            return sorted({
                str(item).strip().upper()
                for item in anomalies
                if isinstance(item, str) and item.strip()
            }), "output"

    metadata = record.get(
        "DETECTED_ANOMALIES",
        record.get("detected_anomalies")
    )

    if isinstance(metadata, list):
        return sorted({
            str(item).strip().upper()
            for item in metadata
            if isinstance(item, str) and item.strip()
        }), "metadata"

    return [], "unparsed"


def audit_dataset_distribution(file_path):
    path = Path(file_path)

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Dataset must contain a JSON array.")

    if any(not isinstance(record, dict) for record in data):
        raise ValueError("Every dataset record must be a JSON object.")

    total_records = len(data)

    languages = Counter()
    language_sources = Counter()

    risk_levels = Counter()
    risk_sources = Counter()

    anomalies_count = Counter()
    anomaly_sources = Counter()

    high_risk_anomalies = Counter()
    low_risk_anomalies = Counter()

    cost_co_occurrences = Counter()

    language_risk_distribution = {
        "en": Counter(),
        "sw": Counter(),
        "unknown": Counter(),
    }

    high_risk_with_cost = 0
    high_risk_without_cost = 0
    high_risk_unparsed = 0

    unknown_language_indices = []
    unknown_risk_indices = []
    recovered_risk_indices = []
    risk_conflict_indices = []
    unparsed_anomaly_indices = []
    high_risk_empty_indices = []
    low_risk_anomaly_indices = []

    for index, record in enumerate(data):

        # Language distribution
        language, language_source = detect_language(record)

        languages[language] += 1
        language_sources[language_source] += 1

        if language == "unknown":
            unknown_language_indices.append(index)

        # Risk distribution
        risk, risk_source, conflict = extract_risk(record)

        risk_levels[risk] += 1
        risk_sources[risk_source] += 1

        language_risk_distribution[language][risk] += 1

        if risk == "Unknown":
            unknown_risk_indices.append(index)

        if risk_source == "metadata":
            recovered_risk_indices.append(index)

        if conflict:
            risk_conflict_indices.append(index)

        # Anomaly distribution
        anomalies, anomaly_source = extract_anomalies(record)

        anomaly_sources[anomaly_source] += 1

        if anomaly_source == "unparsed":
            unparsed_anomaly_indices.append(index)

        for anomaly in anomalies:
            anomalies_count[anomaly] += 1

            if risk == "High":
                high_risk_anomalies[anomaly] += 1

            elif risk == "Low":
                low_risk_anomalies[anomaly] += 1

        # Cost anomaly correlation
        if risk == "High":

            if anomaly_source == "unparsed":
                high_risk_unparsed += 1

            elif "COST_ANOMALY" in anomalies:
                high_risk_with_cost += 1

                for anomaly in anomalies:
                    if anomaly != "COST_ANOMALY":
                        cost_co_occurrences[anomaly] += 1

            else:
                high_risk_without_cost += 1

            if anomaly_source != "unparsed" and not anomalies:
                high_risk_empty_indices.append(index)

        if risk == "Low" and anomalies:
            low_risk_anomaly_indices.append(index)

    high_risk_total = risk_levels["High"]
    low_risk_total = risk_levels["Low"]

    # ==========================================
    # REPORT
    # ==========================================

    print("=" * 68)
    print("              DATASET BIAS & DISTRIBUTION REPORT")
    print("=" * 68)

    print(f"Dataset                : {path.name}")
    print(f"Total Analyzed Records : {total_records}")
    print(f"Languages              : {dict(languages)}")
    print(f"Risk Levels            : {dict(risk_levels)}")

    # Language distribution
    print("\n[1] LANGUAGE DISTRIBUTION")
    print("-" * 68)

    for language, label in [
        ("en", "English"),
        ("sw", "Kiswahili"),
        ("unknown", "Unknown"),
    ]:
        count = languages[language]

        print(
            f" - {label:<15}: {count:5d} "
            f"({percentage(count, total_records):6.2f}%)"
        )

    print("\nLanguage identification sources:")

    for source, count in language_sources.items():
        print(f" - {source:<15}: {count}")

    # Risk distribution
    print("\n[2] RISK LEVEL DISTRIBUTION")
    print("-" * 68)

    for risk in ["High", "Low", "Unknown"]:
        count = risk_levels[risk]

        print(
            f" - {risk:<15}: {count:5d} "
            f"({percentage(count, total_records):6.2f}%)"
        )

    print("\nRisk identification sources:")

    for source, count in risk_sources.items():
        print(f" - {source:<15}: {count}")

    # Risk distribution per language
    print("\n[3] RISK DISTRIBUTION BY LANGUAGE")
    print("-" * 68)

    for language, label in [
        ("en", "English"),
        ("sw", "Kiswahili"),
        ("unknown", "Unknown"),
    ]:
        language_total = languages[language]

        if not language_total:
            continue

        distribution = language_risk_distribution[language]

        print(f"\n {label} ({language_total} records):")

        for risk in ["High", "Low", "Unknown"]:
            count = distribution[risk]

            print(
                f"   - {risk:<10}: {count:5d} "
                f"({percentage(count, language_total):6.2f}%)"
            )

    # Overall anomaly frequency
    print("\n[4] ANOMALY FREQUENCY (OVERALL)")
    print("-" * 68)

    for anomaly, count in anomalies_count.most_common():
        print(
            f" - {anomaly:<23}: {count:5d} "
            f"({percentage(count, total_records):6.2f}%)"
        )

    # High-risk anomaly frequency
    print(
        f"\n[5] ANOMALY FREQUENCY IN HIGH-RISK CLAIMS "
        f"({high_risk_total} TOTAL)"
    )
    print("-" * 68)

    for anomaly, count in high_risk_anomalies.most_common():
        print(
            f" - {anomaly:<23}: {count:5d} "
            f"({percentage(count, high_risk_total):6.2f}%)"
        )

    # Low-risk anomaly frequency
    print(
        f"\n[6] ANOMALY FREQUENCY IN LOW-RISK CLAIMS "
        f"({low_risk_total} TOTAL)"
    )
    print("-" * 68)

    if low_risk_anomalies:
        for anomaly, count in low_risk_anomalies.most_common():
            print(
                f" - {anomaly:<23}: {count:5d} "
                f"({percentage(count, low_risk_total):6.2f}%)"
            )
    else:
        print(" No anomaly labels found in low-risk claims.")

    # Cost anomaly diagnostics
    print("\n[7] COST ANOMALY BIAS DIAGNOSTICS")
    print("-" * 68)

    cost_percentage = percentage(
        high_risk_with_cost, high_risk_total
    )

    no_cost_percentage = percentage(
        high_risk_without_cost, high_risk_total
    )

    print(
        f" High-risk claims WITH cost anomaly    : "
        f"{high_risk_with_cost} ({cost_percentage:.2f}%)"
    )

    print(
        f" High-risk claims WITHOUT cost anomaly : "
        f"{high_risk_without_cost} ({no_cost_percentage:.2f}%)"
    )

    print(
        f" High-risk claims with unparsed labels : "
        f"{high_risk_unparsed}"
    )

    print("\n Cost anomaly co-occurrence:")

    for anomaly, count in cost_co_occurrences.most_common():
        print(
            f"   + {anomaly:<23}: {count:5d} "
            f"({percentage(count, high_risk_with_cost):6.2f}%)"
        )

    # Data quality checks
    print("\n[8] DATA QUALITY DIAGNOSTICS")
    print("-" * 68)

    print(
        f" Missing language metadata recovered : "
        f"{language_sources['instruction']}"
    )

    print(
        f" Risk labels recovered from metadata : "
        f"{len(recovered_risk_indices)}"
    )

    print(
        f" Unknown languages                   : "
        f"{len(unknown_language_indices)}"
    )

    print(
        f" Unknown risk levels                 : "
        f"{len(unknown_risk_indices)}"
    )

    print(
        f" Conflicting risk labels             : "
        f"{len(risk_conflict_indices)}"
    )

    print(
        f" Unparsed anomaly lists              : "
        f"{len(unparsed_anomaly_indices)}"
    )

    print(
        f" High-risk records without anomalies : "
        f"{len(high_risk_empty_indices)}"
    )

    print(
        f" Low-risk records with anomalies     : "
        f"{len(low_risk_anomaly_indices)}"
    )

    print("\n Anomaly identification sources:")

    for source, count in anomaly_sources.items():
        print(f"   - {source:<15}: {count}")

    unexpected_anomalies = sorted(
        set(anomalies_count) - set(EXPECTED_ANOMALIES)
    )

    if unexpected_anomalies:
        print(f"\n Unexpected anomaly labels: {unexpected_anomalies}")

    # Record indices for further investigation
    diagnostics = {
        "Unknown language": unknown_language_indices,
        "Unknown risk": unknown_risk_indices,
        "Recovered risk": recovered_risk_indices,
        "Conflicting risk": risk_conflict_indices,
        "Unparsed anomalies": unparsed_anomaly_indices,
        "High risk without anomalies": high_risk_empty_indices,
        "Low risk with anomalies": low_risk_anomaly_indices,
    }

    print("\n[9] RECORDS REQUIRING INSPECTION")
    print("-" * 68)
    print(" Record indices are zero-based.")

    for label, indices in diagnostics.items():
        if indices:
            preview = indices[:20]
            remaining = len(indices) - len(preview)

            suffix = (
                f" (+{remaining} more)"
                if remaining > 0
                else ""
            )

            print(f" - {label}: {preview}{suffix}")

    # Final assessment
    print("\n[10] DISTRIBUTION ASSESSMENT")
    print("-" * 68)

    if high_risk_total == 0:
        print(" No high-risk records available for cost analysis.")

    elif high_risk_unparsed:
        print(
            " WARNING: Some high-risk anomaly labels could not "
            "be parsed. Cost distribution may be incomplete."
        )

    elif cost_percentage > 60:
        print(
            f" WARNING: {cost_percentage:.2f}% of high-risk "
            "records contain COST_ANOMALY."
        )

        print(
            " This may encourage the model to rely too heavily "
            "on treatment cost."
        )

    else:
        print(
            f" PASS: COST_ANOMALY appears in "
            f"{cost_percentage:.2f}% of high-risk records."
        )

        print(
            " Cost anomaly frequency is below the configured "
            "60% concentration threshold."
        )

    print(
        "\n Note: Dataset distribution alone does not establish "
        "model accuracy, fairness or absence of shortcut learning."
    )

    print("=" * 68)

    return {
        "dataset": path.name,
        "total_records": total_records,
        "languages": dict(languages),
        "language_sources": dict(language_sources),
        "risk_levels": dict(risk_levels),
        "risk_sources": dict(risk_sources),
        "language_risk_distribution": {
            language: dict(counts)
            for language, counts
            in language_risk_distribution.items()
        },
        "anomalies": dict(anomalies_count),
        "high_risk_anomalies": dict(high_risk_anomalies),
        "low_risk_anomalies": dict(low_risk_anomalies),
        "anomaly_sources": dict(anomaly_sources),
        "cost_anomaly": {
            "high_risk_with_cost": high_risk_with_cost,
            "high_risk_without_cost": high_risk_without_cost,
            "high_risk_unparsed": high_risk_unparsed,
            "percentage": round(cost_percentage, 2),
            "co_occurrences": dict(cost_co_occurrences),
        },
        "unexpected_anomalies": unexpected_anomalies,
        "diagnostics": diagnostics,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Audit insurance fraud training dataset distribution."
    )

    parser.add_argument(
        "dataset",
        nargs="?",
        default=DEFAULT_DATASET,
        help="Path to the dataset JSON file.",
    )

    parser.add_argument(
        "--json-output",
        default=None,
        help="Optional path to save the audit results as JSON.",
    )

    args = parser.parse_args()

    if args.json_output:
        if Path(args.dataset).resolve() == Path(args.json_output).resolve():
            parser.error("Audit output must not overwrite the dataset.")

    try:
        report = audit_dataset_distribution(args.dataset)

        if args.json_output:
            output_path = Path(args.json_output)

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with output_path.open("w", encoding="utf-8") as file:
                json.dump(
                    report,
                    file,
                    indent=2,
                    ensure_ascii=False,
                )

            print(f"\nAudit results saved to: {output_path}")

    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()