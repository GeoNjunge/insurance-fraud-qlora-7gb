DATASET BIAS & DISTRIBUTION REPORT
====================================================================
Dataset                : train_sft_patched.json
Total Analyzed Records : 1572
Languages              : {'sw': 753, 'en': 819}
Risk Levels            : {'High': 905, 'Low': 667}

[1] LANGUAGE DISTRIBUTION
--------------------------------------------------------------------
 - English        :   819 ( 52.10%)
 - Kiswahili      :   753 ( 47.90%)
 - Unknown        :     0 (  0.00%)

Language identification sources:
 - instruction    : 1165
 - metadata       : 407

[2] RISK LEVEL DISTRIBUTION
--------------------------------------------------------------------
 - High           :   905 ( 57.57%)
 - Low            :   667 ( 42.43%)
 - Unknown        :     0 (  0.00%)

Risk identification sources:
 - output         : 1569
 - metadata       : 3

[3] RISK DISTRIBUTION BY LANGUAGE
--------------------------------------------------------------------

 English (819 records):
   - High      :   466 ( 56.90%)
   - Low       :   353 ( 43.10%)
   - Unknown   :     0 (  0.00%)

 Kiswahili (753 records):
   - High      :   439 ( 58.30%)
   - Low       :   314 ( 41.70%)
   - Unknown   :     0 (  0.00%)

[4] ANOMALY FREQUENCY (OVERALL)
--------------------------------------------------------------------
 - SOFTWARE_ANOMALY       :   403 ( 25.64%)
 - PROCEDURE_MISMATCH     :   367 ( 23.35%)
 - DATE_ANOMALY           :   336 ( 21.37%)
 - COST_ANOMALY           :   243 ( 15.46%)
 - GENDER_MISMATCH        :    95 (  6.04%)

[5] ANOMALY FREQUENCY IN HIGH-RISK CLAIMS (905 TOTAL)
--------------------------------------------------------------------
 - SOFTWARE_ANOMALY       :   403 ( 44.53%)
 - PROCEDURE_MISMATCH     :   367 ( 40.55%)
 - DATE_ANOMALY           :   336 ( 37.13%)
 - COST_ANOMALY           :   243 ( 26.85%)
 - GENDER_MISMATCH        :    95 ( 10.50%)

[6] ANOMALY FREQUENCY IN LOW-RISK CLAIMS (667 TOTAL)
--------------------------------------------------------------------
 No anomaly labels found in low-risk claims.

[7] COST ANOMALY BIAS DIAGNOSTICS
--------------------------------------------------------------------
 High-risk claims WITH cost anomaly    : 243 (26.85%)
 High-risk claims WITHOUT cost anomaly : 661 (73.04%)
 High-risk claims with unparsed labels : 1

 Cost anomaly co-occurrence:
   + SOFTWARE_ANOMALY       :    85 ( 34.98%)
   + DATE_ANOMALY           :    82 ( 33.74%)
   + PROCEDURE_MISMATCH     :    64 ( 26.34%)
   + GENDER_MISMATCH        :    37 ( 15.23%)

[8] DATA QUALITY DIAGNOSTICS
--------------------------------------------------------------------
 Missing language metadata recovered : 1165
 Risk labels recovered from metadata : 3
 Unknown languages                   : 0
 Unknown risk levels                 : 0
 Conflicting risk labels             : 0
 Unparsed anomaly lists              : 1
 High-risk records without anomalies : 0
 Low-risk records with anomalies     : 0

 Anomaly identification sources:
   - output         : 1571
   - unparsed       : 1

[9] RECORDS REQUIRING INSPECTION
--------------------------------------------------------------------
 Record indices are zero-based.
 - Recovered risk: [1330, 1347, 1408]
 - Unparsed anomalies: [1527]

[10] DISTRIBUTION ASSESSMENT
--------------------------------------------------------------------
 WARNING: Some high-risk anomaly labels could not be parsed. Cost distribution may be incomplete.

 Note: Dataset distribution alone does not establish model accuracy, fairness or absence of shortcut learning.