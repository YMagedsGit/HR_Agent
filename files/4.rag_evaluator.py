"""
RAG-lite Layer
==============
Embeds all JDs into a FAISS index, then at inference time retrieves
the most relevant JD for a given resume and passes both to the
fine-tuned model for evaluation.

Install:
    pip install faiss-cpu sentence-transformers

Files needed in the same directory:
    jd_dataset.json
    hr_evaluator_lora/   (your saved LoRA adapter)
"""

import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer
from unsloth import FastLanguageModel

# ─────────────────────────────────────────────────────────────────
# 1. LOAD JDs AND BUILD INDEX
# ─────────────────────────────────────────────────────────────────

def build_jd_text(jd):
    """
    Convert a JD dict into a single string for embedding.
    Include the fields that best represent what the role needs.
    Do NOT include company context or nice-to-have —
    those are noise for retrieval purposes.
    """
    return (
        f"Title: {jd['title']} "
        f"Seniority: {jd['seniority']} "
        f"Required: {', '.join(jd['required_skills'])} "
        f"Preferred: {', '.join(jd['preferred_skills'])} "
        f"Experience: {jd['experience_years']['min']}-{jd['experience_years']['max']} years"
    )


def build_resume_query(resume_text, target_role=None):
    """
    The resume text as-is is a good query — no special formatting needed.
    The embedding model handles the semantic matching.
    """
    if target_role:
        return f"Target role: {target_role}\n{resume_text}"
    return resume_text


class JDIndex:
    def __init__(self, jd_path="jd_dataset.json"):
        print("Loading embedding model...")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        with open(jd_path) as f:
            self.jds = json.load(f)

        print(f"Embedding {len(self.jds)} JDs...")
        jd_texts      = [build_jd_text(jd) for jd in self.jds]
        embeddings    = self.embedder.encode(jd_texts, show_progress_bar=True)
        embeddings    = np.array(embeddings).astype("float32")

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        # IndexFlatIP = inner product on normalized vectors = cosine similarity
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

        print(f"Index built: {self.index.ntotal} JDs indexed\n")

    def retrieve(self, resume_text, top_k=1, target_role=None):
        """
        Embed the resume and retrieve the top_k most similar JDs.
        Returns a list of (jd_dict, similarity_score) tuples.
        """
        query     = build_resume_query(resume_text, target_role)
        embedding = self.embedder.encode([query]).astype("float32")
        faiss.normalize_L2(embedding)

        scores, indices = self.index.search(embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            results.append((self.jds[idx], float(score)))
        return results


# ─────────────────────────────────────────────────────────────────
# 2. LOAD FINE-TUNED MODEL
# ─────────────────────────────────────────────────────────────────

def load_model(adapter_path="hr_evaluator_lora"):
    print("Loading fine-tuned model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name     = adapter_path,
        max_seq_length = 2048,
        dtype          = None,
        load_in_4bit   = True,
    )
    FastLanguageModel.for_inference(model)
    print("Model ready\n")
    return model, tokenizer


# ─────────────────────────────────────────────────────────────────
# 3. EVALUATOR
# ─────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert technical recruiter. Given a job description and a candidate resume, evaluate the candidate in three steps:
1. Extract and categorize all skills from the resume
2. Compare extracted skills against the job description requirements
3. Score the candidate and provide a hiring decision

Be strict: required skill gaps must significantly lower the score. Preferred skills alone cannot compensate for missing required skills."""


def format_jd_for_prompt(jd):
    return (
        f"Job Title: {jd['title']}\n"
        f"Company Context: {jd['company_context']}\n"
        f"Experience Required: {jd['experience_years']['min']}–{jd['experience_years']['max']} years\n"
        f"Required Skills: {', '.join(jd['required_skills'])}\n"
        f"Preferred Skills: {', '.join(jd['preferred_skills'])}\n"
        f"Responsibilities: {'; '.join(jd['responsibilities'])}"
    )


def evaluate(resume_text, model, tokenizer, jd_index, top_k=1, verbose=True, target_role=None):
    """
    Full pipeline:
      1. Retrieve best matching JD from index
      2. Build prompt
      3. Run fine-tuned model
      4. Return structured output
    """
    # Step 1 — Retrieve
    results      = jd_index.retrieve(resume_text, top_k=top_k, target_role=target_role)
    best_jd, sim = results[0]

    if verbose:
        print(f"Retrieved JD : {best_jd['job_id']} — {best_jd['title']}")
        print(f"Similarity   : {sim:.3f}\n")

    # Step 2 — Build prompt
    jd_text   = format_jd_for_prompt(best_jd)
    user_input = f"JOB DESCRIPTION:\n{jd_text}\n\nCANDIDATE RESUME:\n{resume_text}"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_input},
    ]

    # Step 3 — Inference
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize              = True,
        add_generation_prompt = True,
        return_tensors        = "pt",
    ).to("cuda")

    output = model.generate(
        input_ids,
        max_new_tokens = 600,
        temperature    = 0.2,
        do_sample      = True,
        pad_token_id   = tokenizer.eos_token_id,
    )

    raw_output = tokenizer.decode(
        output[0][input_ids.shape[1]:],
        skip_special_tokens=True
    )

    # Step 4 — Parse JSON from output
    parsed = extract_json(raw_output)

    return {
        "retrieved_jd":  best_jd["job_id"],
        "jd_title":      best_jd["title"],
        "similarity":    sim,
        "raw_reasoning": raw_output,
        "evaluation":    parsed,
    }


def extract_json(text):
    last_brace = text.rfind("}")
    if last_brace == -1:
        return None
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


# ─────────────────────────────────────────────────────────────────
# 4. RUN
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Build the index once — reuse across all evaluations
    jd_index = JDIndex("jd_dataset.json")
    model, tokenizer = load_model("hr_evaluator_lora")

    # ── Test Resume 1: Should retrieve a Data Scientist JD ──
    resume_1 = """
Years of Experience: 3
Education: MSc in Data Science
Past Roles: Data Analyst, Junior Data Scientist
Domain Experience: fintech
Skills: Python, SQL, scikit-learn, pandas, XGBoost, Matplotlib,
        A/B testing, feature engineering, Airflow, MLflow
""".strip()

    print("=" * 60)
    print("TEST 1 — Partial match Data Scientist")
    print("=" * 60)
    result_1 = evaluate(resume_1, model, tokenizer, jd_index)
    print(result_1["raw_reasoning"])
    print(f"\nFinal evaluation: {result_1['evaluation']}")

    # ── Test Resume 2: Red herring — many tools, few core skills ──
    resume_2 = """
Years of Experience: 4
Education: BSc in Information Systems
Past Roles: IT Support Engineer, Systems Administrator
Domain Experience: logistics
Skills: Jira, Confluence, Slack, Microsoft Excel, PowerPoint,
        team player, results-driven, Trello, Google Workspace, Zoom
""".strip()

    print("\n" + "=" * 60)
    print("TEST 2 — Red herring, no real technical skills")
    print("=" * 60)
    result_2 = evaluate(resume_2, model, tokenizer, jd_index)
    print(result_2["raw_reasoning"])
    print(f"\nFinal evaluation: {result_2['evaluation']}")