"""
Batch Evaluator
===============
Reads a CSV of candidates, evaluates each against the best matching
Data Scientist JD, and returns the top 3 ranked candidates.

Usage:
    - Upload your CSV and this script to Colab
    - Make sure jd_dataset.json and hr_evaluator_lora/ are present
    - Run all cells in order
"""

from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────
# KEY CHANGE: FILTER INDEX TO DATA SCIENTIST JDs ONLY
#
# Instead of letting the retriever pick any JD,
# we restrict it to Data Scientist JDs so every
# candidate is evaluated against the same role family.
# This makes the scores comparable across candidates.
# ─────────────────────────────────────────────

def build_ds_index(jd_path="jd_dataset.json"):
    """Build a FAISS index containing only Data Scientist JDs."""
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    with open(jd_path) as f:
        all_jds = json.load(f)

    # Filter to Data Scientist only
    ds_jds = [j for j in all_jds if j["role"] == "Data Scientist"]
    print(f"Data Scientist JDs in index: {len(ds_jds)}")

    jd_texts   = [build_jd_text(j) for j in ds_jds]
    embeddings = embedder.encode(jd_texts, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return ds_jds, index, embedder


def retrieve_best_ds_jd(cv_text, ds_jds, index, embedder):
    """Retrieve the most relevant Data Scientist JD for this CV."""
    query     = f"Target role: Data Scientist\n{cv_text}"
    embedding = embedder.encode([query]).astype("float32")
    faiss.normalize_L2(embedding)

    scores, indices = index.search(embedding, 1)
    best_jd  = ds_jds[indices[0][0]]
    sim      = float(scores[0][0])
    return best_jd, sim


# ─────────────────────────────────────────────
# EVALUATION FUNCTION
# ─────────────────────────────────────────────

def evaluate_candidate(cv_text, best_jd, model, tokenizer):
    """Run the fine-tuned model on one CV + JD pair."""
    jd_text    = format_jd_for_prompt(best_jd)
    user_input = f"JOB DESCRIPTION:\n{jd_text}\n\nCANDIDATE RESUME:\n{cv_text}"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_input},
    ]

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

    raw = tokenizer.decode(
        output[0][input_ids.shape[1]:],
        skip_special_tokens=True
    )

    parsed = extract_json(raw)
    return raw, parsed


# ─────────────────────────────────────────────
# BATCH LOOP
# ─────────────────────────────────────────────

def run_batch(csv_path):
    df = pd.read_csv(csv_path)

    # Build the Data Scientist restricted index
    ds_jds, ds_index, embedder = build_ds_index()

    results = []

    print(f"Evaluating {len(df)} candidates...\n")

    for _, row in df.iterrows():
        candidate_id   = row["id"]
        name           = row["name"]
        age            = row["age"]
        cv_text        = row["CV"]

        # Retrieve best matching DS JD for this CV
        best_jd, sim = retrieve_best_ds_jd(cv_text, ds_jds, ds_index, embedder)

        # Run model
        raw_trace, parsed = evaluate_candidate(cv_text, best_jd, model, tokenizer)

        if parsed is None:
            print(f"  [{candidate_id}] {name} — parse failed, skipping")
            continue

        results.append({
            "id":           candidate_id,
            "name":         name,
            "age":          age,
            "score":        parsed["score"],
            "decision":     parsed["decision"],
            "strengths":    parsed["strengths"],
            "weaknesses":   parsed["weaknesses"],
            "matched_jd":   best_jd["job_id"],
            "jd_title":     best_jd["title"],
            "similarity":   round(sim, 3),
            "raw_trace":    raw_trace,
        })

        print(f"  [{candidate_id}] {name:<20} score: {parsed['score']:>3}  decision: {parsed['decision']}")

    return results


# ─────────────────────────────────────────────
# RANK AND DISPLAY TOP 3
# ─────────────────────────────────────────────

def show_top3(results):
    # Sort by score descending
    ranked = sorted(results, key=lambda x: x["score"], reverse=True)
    top3   = ranked[:3]

    print("\n" + "=" * 60)
    print("TOP 3 DATA SCIENTIST CANDIDATES")
    print("=" * 60)

    for rank, candidate in enumerate(top3, 1):
        print(f"\nRank #{rank}")
        print(f"  Name       : {candidate['name']}  (age {candidate['age']})")
        print(f"  Score      : {candidate['score']} / 100")
        print(f"  Decision   : {candidate['decision']}")
        print(f"  Matched JD : {candidate['jd_title']}")
        print(f"  Strengths  :")
        for s in candidate["strengths"]:
            print(f"    + {s}")
        print(f"  Weaknesses :")
        for w in candidate["weaknesses"]:
            print(f"    - {w}")

    # Save full results to CSV for review
    output_rows = []
    for r in ranked:
        output_rows.append({
            "rank":       ranked.index(r) + 1,
            "id":         r["id"],
            "name":       r["name"],
            "age":        r["age"],
            "score":      r["score"],
            "decision":   r["decision"],
            "matched_jd": r["matched_jd"],
            "strengths":  " | ".join(r["strengths"]),
            "weaknesses": " | ".join(r["weaknesses"]),
        })

    pd.DataFrame(output_rows).to_csv("evaluation_results.csv", index=False)
    print("\nFull ranked results saved to evaluation_results.csv")

    return top3


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────

results = run_batch("developers_cvs.csv")
top3    = show_top3(results)