"""
Reasoning Trace Generator
=========================
Takes each resume-JD pair and calls an LLM to generate a structured
chain-of-thought evaluation trace.

This trace is your training data. The model you fine-tune will learn
to replicate this reasoning process, not just the final score.

Reads : resume_jd_pairs.json
Writes: reasoning_traces.json
        instruction_dataset.jsonl  <- ready for Unsloth fine-tuning

Requirements:
    pip install openai tqdm requests

"""

import time
import os
import re
from tqdm import tqdm
from openai import OpenAI
import requests


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

POE_API_KEY = os.getenv("POE_API_KEY")

if not POE_API_KEY:
    raise ValueError("POE_API_KEY not found. Please export it in your terminal.")
MODEL_NAME   = "gemma-4-31b" # Economical choice for 216 resumes
BATCH_SIZE   = 10
DRIVE_PATH   = "/content/drive/MyDrive/HR_Agent_Project" # Was run on colab

# File names
INPUT_FILE    = "resume_jd_pairs.json"
OUTPUT_JSONL  = "instruction_dataset.jsonl"
CHECKPOINT_FILE = "processed_ids.txt" # To track what we've already done

client = OpenAI(api_key=POE_API_KEY, base_url="https://api.poe.com/v1")

def get_poe_balance():
    """Fetches current point balance from the Poe Usage API."""
    headers = {"Authorization": f"Bearer {POE_API_KEY}"}
    try:
        response = requests.get("https://api.poe.com/usage/current_balance", headers=headers)
        return response.json().get("current_point_balance", 0)
    except Exception as e:
        print(f"Could not fetch balance: {e}")
        return None

# Ensure Drive folder exists
if not os.path.exists(DRIVE_PATH):
    os.makedirs(DRIVE_PATH)

# ─────────────────────────────────────────────────────────────────
# THE PROMPT
#
# Key decisions made here:
#   1. Three explicit steps force the model to reason before scoring
#   2. The rubric weights match your approximate_score() function
#   3. The output is valid JSON — makes parsing reliable
#   4. "Do not use markdown" prevents ```json fences breaking parsing
# ─────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a senior technical recruiter with 10 years of experience evaluating engineering and data candidates.

Given a Job Description and a Resume, evaluate the candidate in exactly three steps.

STEP 1 - SKILL EXTRACTION:
List all skills found in the resume. Categorize each as one of:
- core_technical: programming languages, CS fundamentals, domain algorithms
- frameworks_tools: libraries, platforms, cloud services, dev tools
- domain_knowledge: industry context, business domain familiarity
- soft_skills: communication, leadership, process skills

STEP 2 - SKILL COMPARISON:
Compare the extracted skills against the job description.
- required_matched: which required skills the candidate has
- required_missing: which required skills are absent
- preferred_matched: which preferred skills the candidate has
- experience_assessment: does years of experience fit the role? explain why

STEP 3 - SCORING:
Score using this exact rubric:
- Required skills coverage: up to 50 points (matched/total * 50)
- Preferred skills coverage: up to 20 points (matched/total * 20)
- Experience fit: up to 20 points (full points if within range, penalize under/over)
- Domain relevance: up to 10 points

Then output a JSON object with these exact keys:
{
  "score": <integer 0-100>,
  "strengths": [<list of strings, 2-4 items>],
  "weaknesses": [<list of strings, 2-4 items>],
  "decision": <"strong_yes" | "interview" | "maybe" | "no">
}

Decision thresholds:
- strong_yes: score >= 78
- interview:  score >= 62
- maybe:      score >= 40
- no:         score < 40

Rules:
- Be strict. A candidate with many preferred skills but few required skills must score low.
- Experience significantly above the role range (overqualified) should penalize the score.
- Do not reward buzzwords or vague terms like "results-driven" or "team player".
- Output only the three steps and the final JSON. Do not use markdown formatting."""


def build_user_prompt(pair):
    return f"""JOB DESCRIPTION:
{pair['jd_text']}

CANDIDATE RESUME:
{pair['resume_text']}

Evaluate this candidate following the three-step process."""


# ─────────────────────────────────────────────────────────────────
# PARSING
#
# The LLM will write STEP 1, STEP 2, STEP 3 and then a JSON block.
# We extract the JSON from the end of the response.
# This is intentionally simple — if parsing fails we log and skip.
# ─────────────────────────────────────────────────────────────────

def extract_json(text):
    """
    Extract the last JSON object from the LLM response.
    The model writes reasoning first, JSON last — so we search from the end.
    """
    # Find the last { ... } block
    last_brace = text.rfind("}")
    if last_brace == -1:
        return None

    # Walk backwards to find matching opening brace
    depth = 0
    for i in range(last_brace, -1, -1):
        if text[i] == "}":
            depth += 1
        elif text[i] == "{":
            depth -= 1
        if depth == 0:
            try:
                return json.loads(text[i:last_brace+1])
            except json.JSONDecodeError:
                return None
    return None


def validate_label(label):
    """Check the parsed JSON has the required keys and valid values."""
    required_keys = {"score", "strengths", "weaknesses", "decision"}
    valid_decisions = {"strong_yes", "interview", "maybe", "no"}

    if not required_keys.issubset(label.keys()):
        return False
    if not isinstance(label["score"], int) or not (0 <= label["score"] <= 100):
        return False
    if label["decision"] not in valid_decisions:
        return False
    if not isinstance(label["strengths"], list) or not isinstance(label["weaknesses"], list):
        return False
    return True


# ─────────────────────────────────────────────────────────────────
# INSTRUCTION FORMAT BUILDER
#
# This converts each trace into the Alpaca-style format that
# Unsloth expects for fine-tuning.
#
# The model learns:
#   input  = system instruction + JD + Resume
#   output = the full three-step reasoning trace + final JSON
#
# Notice the output includes the FULL trace, not just the JSON.
# This is what forces the model to reason before it scores.
# ─────────────────────────────────────────────────────────────────

INSTRUCTION_TEXT = """You are an expert technical recruiter. Given a job description and a candidate resume, evaluate the candidate in three steps:
1. Extract and categorize all skills from the resume
2. Compare extracted skills against the job description requirements
3. Score the candidate and provide a hiring decision

Be strict: required skill gaps must significantly lower the score. Preferred skills alone cannot compensate for missing required skills."""


def build_instruction_record(pair, raw_trace, parsed_label):
    return {
        "instruction": INSTRUCTION_TEXT,
        "input": f"JOB DESCRIPTION:\n{pair['jd_text']}\n\nCANDIDATE RESUME:\n{pair['resume_text']}",
        "output": raw_trace,   # full reasoning trace including the JSON at the end
        "metadata": {
            "pair_id":   pair["pair_id"],
            "archetype": pair["archetype"],
            "jd_id":     pair["jd_id"],
            "score":     parsed_label["score"],
            "decision":  parsed_label["decision"],
        }
    }


# ─────────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────────

def generate_trace_poe(pair):
    prompt = build_user_prompt(pair)

    for attempt in range(3):
        try:
            # Poe uses the standard chat completions format
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"\n  Poe API Attempt {attempt+1} failed: {e}")
            time.sleep(5 * (attempt + 1))
    return None


def main():
    with open(INPUT_FILE) as f:
        pairs = json.load(f)

    # 1. Load progress from checkpoint
    processed_ids = set()
    if os.path.exists(os.path.join(DRIVE_PATH, CHECKPOINT_FILE)):
        with open(os.path.join(DRIVE_PATH, CHECKPOINT_FILE), "r") as f:
            processed_ids = set(line.strip() for line in f)

    # Filter out already processed pairs
    remaining_pairs = [p for p in pairs if str(p["pair_id"]) not in processed_ids]

    print(f"Total: {len(pairs)} | Already Done: {len(processed_ids)} | Remaining: {len(remaining_pairs)}")

    batch_buffer = []
    start_balance = get_poe_balance()
    for i, pair in enumerate(tqdm(remaining_pairs)):
        raw_trace = generate_trace_poe(pair)

        if raw_trace:
            parsed = extract_json(raw_trace)
            if parsed:
                instr = build_instruction_record(pair, raw_trace, parsed)
                batch_buffer.append(instr)
                processed_ids.add(str(pair["pair_id"]))

        # 2. Batch Save Logic
        if len(batch_buffer) >= BATCH_SIZE or i == len(remaining_pairs) - 1:
            # Append to the JSONL file on Drive
            drive_file_path = os.path.join(DRIVE_PATH, OUTPUT_JSONL)
            with open(drive_file_path, "a") as f:
                for record in batch_buffer:
                    f.write(json.dumps(record) + "\n")
            end_balance = get_poe_balance()
            consumed = start_balance - end_balance
            avg_per_resume = consumed / BATCH_SIZE
            start_balance = end_balance

            # Save the updated processed IDs (Checkpoint)
            with open(os.path.join(DRIVE_PATH, CHECKPOINT_FILE), "w") as f:
                for pid in processed_ids:
                    f.write(f"{pid}\n")

            print(f"\n[Batch Saved] {len(batch_buffer)} records moved to Drive. Total safe: {len(processed_ids)}")
            batch_buffer = [] # Clear the buffer
            print(f"Points Consumed: {consumed}")
            print(f"Average points per resume: {avg_per_resume:.1f}")

if __name__ == "__main__":
    main()