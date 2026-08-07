import os
import time
import random
from dotenv import load_dotenv
from groq import Groq
from google import genai

load_dotenv()

# ==========================================
# 1. DYNAMICALLY LOAD KEYS FROM .ENV
# ==========================================
def collect_env_keys(prefix):
    """Collects keys named PREFIX_1, PREFIX_2, etc., from environment."""
    keys = []
    idx = 1
    while True:
        key = os.getenv(f"{prefix}_{idx}")
        if not key:
            break
        keys.append(key)
        idx += 1
    return keys

GROQ_KEYS = collect_env_keys("GROQ_API_KEY")
GEMINI_KEYS = collect_env_keys("GEMINI_API_KEY")

# Primary models to cycle through per Groq key
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
    "gemma2-9b-it"
]
GEMINI_MODEL = "gemini-2.5-flash"

# Validate that keys are present
if not GROQ_KEYS:
    raise ValueError("No GROQ_API_KEY_x entries found in .env")
if not GEMINI_KEYS:
    raise ValueError("No GEMINI_API_KEY_x entries found in .env")

# ==========================================
# 2. ROTATION DISPATCHER ENGINE
# ==========================================
def generate_with_tiered_fallback(system_prompt, user_prompt):
    # Tier 1: Loop through all Groq API Keys
    for g_idx, g_key in enumerate(GROQ_KEYS):
        client = Groq(api_key=g_key)
        for model in GROQ_MODELS:
            try:
                completion = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.85
                )
                return completion.choices[0].message.content, f"Groq Account #{g_idx+1} ({model})"
            except Exception as e:
                # Catch 429 rate limit or connection failure and proceed
                print(f"Groq Key #{g_idx+1} with {model} failed. Rotating...")
                continue

    # Tier 2: Loop through all Gemini API Keys if Groq keys are exhausted
    print("All Groq keys/models exhausted! Falling back to Gemini Keys...")
    for m_idx, m_key in enumerate(GEMINI_KEYS):
        try:
            client = genai.Client(api_key=m_key)
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=f"{system_prompt}\n\n{user_prompt}"
            )
            return response.text, f"Gemini Account #{m_idx+1} ({GEMINI_MODEL})"
        except Exception as e:
            print(f"Gemini Key #{m_idx+1} failed. Rotating...")
            continue

    raise Exception("Fatal: All provided Groq and Gemini API keys have hit their rate limits.")