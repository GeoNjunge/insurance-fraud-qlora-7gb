---
language:
- en
- sw
license: llama3.2
library_name: gguf
pipeline_tag: text-generation
tags:
- medical-fraud
- insurance
- healthcare
- llama-3.2
- swahili
- quantization
- edge-ai
- qlora
---

# Llama 3.2 3B – Bilingual Health Insurance Fraud Auditor (GGUF)

## About the project

I built this model during the Africa Deep Tech Hackathon 2026 to explore how small language models could assist with health insurance claim auditing in Kenya and potentially other parts of East Africa.

One of the things I wanted to explore was whether a model could analyze insurance claims and explain suspicious findings in both English and Kiswahili without requiring expensive hardware or a constant internet connection.

The final model is a fine-tuned version of Llama 3.2 3B Instruct, quantized to run on a CPU. It takes structured insurance claims containing clinical notes, billing information and document metadata, identifies possible inconsistencies and explains why a claim may require further investigation.

The intention is not to replace insurance auditors or automatically reject claims, but to help identify claims that may need closer examination.

## What the model looks for

The model was trained to identify five types of anomalies:

| Anomaly | Description |
|---|---|
| `PROCEDURE_MISMATCH` | The clinical notes do not match the treatment being claimed. |
| `COST_ANOMALY` | The requested payment is unusually high compared to the expected cost of a procedure. |
| `DATE_ANOMALY` | Document timestamps contain inconsistencies, such as a modification date preceding the creation date. |
| `SOFTWARE_ANOMALY` | Document metadata indicates the use of potentially unexpected authoring software. |
| `GENDER_MISMATCH` | Patient demographic information appears inconsistent with the claimed procedure and may require verification. |

The model returns the detected anomalies, an explanation in the requested language and a risk classification.

These anomalies are indicators for further investigation rather than proof that fraud has occurred.

## How the project evolved

### Initial experiments

I initially experimented with Qwen 2.5 1.5B Instruct using a relatively small dataset of 146 examples.

The smaller model was attractive because of its memory requirements, but the early results were not particularly good. After 60 training steps, the model could sometimes identify suspicious claims correctly, but its Kiswahili explanations contained malformed words, incomplete sentences and contradictory statements.

Another problem I encountered during experimentation was the tendency to flag legitimate claims as suspicious. This made me spend considerably more time working on the dataset rather than simply increasing the number of training steps.

I eventually switched to Llama 3.2 3B Instruct, expanded the dataset and changed how the model was trained.

### Dataset generation

Since I did not have access to a labelled collection of real insurance claims, I generated synthetic claims based on common insurance fraud scenarios.

I used language models through Groq and Gemini APIs to generate clinical narratives and audit explanations in English and Kiswahili. The claim details were constructed using predefined clinical scenarios, payment ranges, document timestamps and other metadata.

I also wrote scripts to inspect the generated data, remove incorrectly labelled examples, check anomaly distributions and identify inconsistencies between the claims and their expected responses.

The dataset went through several iterations before arriving at the final training version.

### Addressing unwanted correlations

One concern during dataset preparation was that the model might associate expensive medical procedures with fraud, even when the treatment and documentation were legitimate.

To address this, I generated additional examples where treatment costs were within the expected range but other inconsistencies were present. I also included legitimate claims so that the model would encounter both suspicious and consistent documentation.

The additional examples covered individual anomalies as well as combinations of anomalies that did not involve unusually high treatment costs.

The original training dataset contained 1,165 examples. An additional 407 examples were added during this process, bringing the final dataset to 1,572 records.

## Dataset distribution

### Language distribution

| Language | Records | Percentage |
|---|---:|---:|
| English | 819 | 52.1% |
| Kiswahili | 753 | 47.9% |
| **Total** | **1,572** | **100%** |

Language counts were recovered from the analysis instructions where explicit language metadata had been removed during dataset preparation. These figures represent the intended response language rather than an independent assessment of translation quality.

### Risk distribution

| Risk level | Records | Percentage |
|---|---:|---:|
| High | 905 | 57.6% |
| Low | 667 | 42.4% |
| **Total** | **1,572** | **100%** |

The dataset contains both single-anomaly and multiple-anomaly claims.

Although I checked the distribution of the training data, further evaluation is needed to determine whether the additional examples reduced false positives and improved the model's ability to generalize.

## Fine-tuning

The final model was trained using Unsloth and QLoRA on a Google Colab instance with an NVIDIA Tesla T4 GPU.

I used QLoRA because loading and fine-tuning all the model parameters at their original precision would have required more GPU memory than was available.

Instead of updating the entire model, approximately 24.31 million parameters were trained, representing about 0.75% of the model's total parameters.

For the final experiment, I also used response-only training so that the training loss was calculated on the assistant's answers rather than the entire input claim.

### Training configuration

| Parameter | Value |
|---|---|
| Base model | Llama 3.2 3B Instruct |
| Fine-tuning method | QLoRA / Supervised Fine-Tuning |
| Training examples | 1,572 |
| Completed training steps | 250 |
| Maximum training sequence length | 2,048 tokens |
| LoRA rank | 16 |
| LoRA alpha | 16 |
| Learning rate | 2e-4 |
| Effective batch size | 8 |
| Optimizer | AdamW 8-bit |
| Learning rate scheduler | Cosine |
| Training hardware | NVIDIA Tesla T4 |
| Training duration | Approximately 19 minutes |

The recorded training loss decreased from approximately 1.75 to 0.46 over the course of training.

This is training loss, not validation loss, and should not be interpreted as a measure of fraud detection accuracy.

## Quantization and CPU inference

After fine-tuning, I merged the trained adapters with the base model and exported the model in GGUF format for use with llama.cpp.

The choice of Q4_K_M was mainly driven by memory constraints. I wanted the model to be usable on ordinary computers without a dedicated GPU while retaining enough capability to analyze claims and produce useful explanations.

I also experimented with converting the Q4_K_M model to Q5_K_M. This increased the model size by approximately 15%, but converting an already quantized model to a higher bit width does not recover the information lost during the original quantization.

The published version remains Q4_K_M.

## Model specifications

| Specification | Value |
|---|---|
| Base model | Llama 3.2 3B Instruct |
| Parameters | Approximately 3.2 billion |
| Model format | GGUF |
| Quantization | Q4_K_M |
| Model file size | Approximately 2.02 GB |
| Training context length | 2,048 tokens |
| Languages | English and Kiswahili |
| Inference engine | llama.cpp |
| GPU required for inference | No |

## Performance

The model was benchmarked using the ADTC profiler on a CPU-only environment with an Intel Xeon processor running at 2.20 GHz and approximately 12.7 GB of available RAM.

| Metric | Result |
|---|---:|
| Peak resident memory (RSS) | 3,449.77 MB |
| Steady-state resident memory | 3,339.38 MB |
| Generation speed | 3.16 tokens/sec |
| Time to first token (512 prompt tokens) | 65.24 seconds |
| ARC-Easy normalized accuracy | 70.0% |

The results show that the model can run without a GPU while using approximately 3.45 GB of memory at peak during the benchmark.

Inference is still relatively slow, particularly when processing longer prompts. Performance will vary depending on the processor, available memory, thread configuration and context length.

The ARC-Easy result is a general reasoning benchmark and does not represent the model's accuracy in detecting insurance fraud.

## Running the model locally

The model can be run offline using [llama.cpp](https://github.com/ggml-org/llama.cpp) once the GGUF file has been downloaded.

Create a file called `claim.txt` containing the following example:

```text
### CLAIM SUBMISSION REPORT

[METADATA]
- CREATION_DATE: 2026-05-01
- MODIFICATION_DATE: 2026-04-20
- AUTHOR_SOFTWARE: GRAPHICS_DESIGN_SUITE

[CLAIM_DATA]
- PATIENT_GENDER: MALE
- CLAIMED_DIAGNOSIS: Prostate Surgery
- REQUESTED_PAYMENT: KES 950,000/=

[CLINIC_NOTES]
Mgonjwa alikuja kwa ushauri wa afya ya ngozi.
Hakuna matibabu ya upasuaji yaliyofanyika.

[ANALYSIS_INSTRUCTION]
Tathmini data ya madai na maelezo ya matibabu hapo juu.
Bainisha makosa (anomalies), toa maelezo, na uweke
kiwango cha hatari (risk level).
```

Run the model using:

```bash
./llama-cli \
  -m ./model/llama-3.2-3b-instruct.Q4_K_M.gguf \
  -cnv \
  -f claim.txt \
  -n 256 \
  -c 2048 \
  --temp 0.2 \
  -ngl 0
```

Adjust the model path to match the location of your downloaded GGUF file.

For English responses, replace the analysis instruction with:

```text
Analyze the claim data and clinical notes above.
Identify detected anomalies, provide reasoning,
and set the risk level.
```

## Example inference

In one of the Kiswahili inference tests, the model was given a claim requesting KES 950,000 for prostate surgery, while the clinical notes described a skin consultation with no surgical procedure performed.

The document also contained inconsistent timestamps and unexpected authoring software.

The model identified:

- `COST_ANOMALY`
- `DATE_ANOMALY`
- `PROCEDURE_MISMATCH`

It classified the claim as high risk and provided the following conclusion:

> Kwa sababu ya makosa haya ya gharama, tarehe, na usahihi wa taratibu, hatari ya udanganyifu au makosa ya kifedha ni ya juu, hivyo kiwango cha hatari kinapangwa kuwa Juu.

However, it missed the software anomaly present in the document metadata.

This is one of the limitations observed during testing. While the model can identify several inconsistencies within a single claim, it does not always identify all of them.

## Limitations

This is an experimental model developed during a hackathon, and there are several areas that still need work.

- The training data is synthetic and covers a limited range of medical procedures and fraud scenarios.
- The payment ranges used during dataset generation are simulated benchmarks, not verified official insurance tariffs.
- The quality of the generated Kiswahili explanations can vary.
- The model can miss anomalies or incorrectly flag legitimate claims.
- The model works with structured claim information rather than directly processing PDF documents or scanned medical records.
- A comprehensive evaluation using independently labelled insurance claims has not yet been conducted.
- The model should not be used to automatically reject insurance claims or make clinical decisions.

## Future work

Some of the areas I would like to explore further include:

- Building a separate evaluation dataset with more diverse clinical scenarios.
- Measuring precision, recall, false positive rates and anomaly-specific accuracy.
- Improving Kiswahili language quality and handling mixed English and Kiswahili clinical notes.
- Combining deterministic validation rules with language model analysis.
- Integrating document extraction so that insurance claim PDFs can be processed directly.
- Improving inference speed on low-end CPUs.

## What I learned

One of the main things I learned from this project was how much the quality and composition of a dataset can affect the behaviour of a fine-tuned model.

Increasing the number of training steps was not necessarily going to solve the problems I was seeing. I also had to look at the examples being presented to the model, how they were labelled and whether certain features appeared too frequently alongside particular outcomes.

Working with limited hardware also made me pay more attention to the trade-offs between model size, quantization, memory consumption and inference speed.

There is still quite a bit of room for improvement, but the project was a useful opportunity to explore the process of building a small, domain-specific language model, from dataset generation and fine-tuning to quantization and CPU inference.

## Acknowledgements

- Meta for Llama 3.2.
- The Unsloth team for their fine-tuning tools.
- The llama.cpp contributors for making local inference more accessible.
- The Africa Deep Tech Hackathon 2026 organizers.

## License

The model is distributed under the Llama 3.2 Community License.