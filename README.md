# Fine-Tuned Resume–Job Description Evaluator

A fully local, structured-reasoning HR evaluation system built on a fine-tuned Qwen-2.5-7B model with RAG-lite retrieval. Given a candidate resume and a job description, the model extracts skills, compares them against requirements, and produces a scored hiring decision with explicit reasoning.

---

## What This Project Does

Most resume screening tools match keywords. This system reasons. The model was trained to follow a three-step evaluation process:

1. Extract and categorize all skills from the resume
2. Compare extracted skills against job description requirements
3. Score the candidate using a structured rubric and return a hiring decision

The output is a transparent, auditable evaluation:

```json
{
  "score": 78,
  "strengths": ["Strong alignment with required Python stack", "Direct fintech domain experience"],
  "weaknesses": ["Missing microservices architecture", "No CI/CD experience listed"],
  "decision": "interview"
}
```

---

## Architecture

```
Synthetic JD Dataset (36 JDs)
        +
Synthetic Resume Dataset (288 resume-JD pairs, 8 archetypes)
        |
        v
LLM generates chain-of-thought reasoning traces (216 cleaned traces)
        |
        v
Instruction-tuning dataset (Alpaca format, JSONL)
        |
        v
QLoRA fine-tune on Qwen-2.5-7B-Instruct (4-bit, Unsloth, Colab T4)
        |
        v
Fine-tuned HR Evaluator Model
        |
        v
RAG-lite retrieval layer (FAISS + sentence-transformers)
        |
        v
Batch evaluation pipeline with ranked output
```
---

## Dataset Design

### Job Descriptions

36 JDs generated across 6 roles, 3 seniority levels, and 6 domains.

| Dimension | Values |
|---|---|
| Roles | Data Scientist, Backend Engineer, ML Engineer, Frontend Engineer, DevOps Engineer, Data Engineer |
| Seniority | Junior (0–2 yrs), Mid (3–5 yrs), Senior (6–10 yrs) |
| Domains | Fintech, Healthtech, E-commerce, SaaS, Media, Logistics |

Each JD includes required skills, preferred skills, responsibilities, experience range, and domain context. Skills are sampled from structured pools split into `core`, `frameworks`, and `tools` — ensuring required and preferred sets never overlap.

### Resume Archetypes

Each JD was paired with one resume per archetype, producing 288 resume-JD pairs. The archetypes control how skills are sampled to produce realistic and challenging training signal:

| Archetype | Required Coverage | Purpose |
|---|---|---|
| `strong_match` | 80–100% | Teaches what a high score looks like |
| `partial_match` | 40–65% | Real gaps despite relevant background |
| `overqualified` | 75–95% | Strong skills, too much experience |
| `underqualified` | 20–45% | Missing skills and experience |
| `red_herring` | 10–30% | Many preferred skills, almost no required skills |
| `career_switcher` | 40–65% | Adjacent domain, partial transfer |
| `perfect_but_sparse` | 90–100% | All required skills, minimal extras |

The `red_herring` archetype is the most important. It forces the model to learn that preferred skill density cannot compensate for required skill gaps — which is what separates structured reasoning from keyword counting.

### Reasoning Traces

Each of the 216 cleaned pairs was passed through an LLM (gemma-4-31b) using poe API with a structured prompt that enforces the three-step evaluation format. The model was instructed to show its arithmetic explicitly:

```
Required skills coverage: (6/7) * 50 = 42.8
Preferred skills coverage: (3/8) * 20 = 7.5
Experience fit: 20 (within range)
Domain relevance: 10
```

The full reasoning trace, including the final JSON, becomes the `output` field in the training data. The model trains on the process, not just the answer.

---

## Scoring Rubric

| Component | Max Points | Notes |
|---|---|---|
| Required skills coverage | 50 | (matched / total) × 50 |
| Preferred skills coverage | 20 | (matched / total) × 20 |
| Experience fit | 20 | Full points if within range; penalized for under or over |
| Domain relevance | 10 | Based on candidate domain experience vs JD domain |

Decision thresholds:

| Decision | Score Range |
|---|---|
| `strong_yes` | ≥ 78 |
| `interview` | 62 – 77 |
| `maybe` | 40 – 61 |
| `no` | < 40 |

---

## Fine-Tuning Details

| Parameter | Value |
|---|---|
| Base model | Qwen/Qwen2.5-7B-Instruct |
| Quantization | 4-bit (bitsandbytes) |
| Method | QLoRA via Unsloth |
| LoRA rank | 16 |
| LoRA alpha | 16 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Batch size | 2 (gradient accumulation 4, effective batch 8) |
| Epochs | 3 |
| Learning rate | 2e-4 with cosine scheduler |
| Max sequence length | 2048 tokens |
| Hardware | Google Colab T4 (15GB VRAM) |
| Final training loss | 0.7 |
| Training time | 15 minutes |

The model was trained in ChatML format which matches Qwen 2.5's pretraining template. Only 0.55% of model parameters were updated during training.

---

## RAG-lite Retrieval

Instead of hardcoding a JD into every prompt, the system embeds all JDs into a FAISS index at startup and retrieves the most semantically relevant JD for each incoming resume. This makes the evaluator scalable — new JDs can be added to the index without retraining the model.

```
Resume text + target role
        |
        v
Embed with all-MiniLM-L6-v2
        |
        v
Cosine similarity search over FAISS index
        |
        v
Top-1 JD retrieved
        |
        v
(Resume + JD) passed to fine-tuned model
```

Retrieval quality improves significantly when the candidate's target role is provided explicitly. Without it, skill overlap between adjacent roles (e.g. Data Scientist vs Data Engineer) can produce incorrect JD matches.

---

## Setup and Usage

### Requirements

```bash
pip install unsloth trl peft accelerate bitsandbytes datasets
pip install faiss-cpu sentence-transformers google-generativeai tqdm pandas
```
### Two Methods 
#### Method 1 Just Run the HR_Agent.ipynb in a **drive mounted notebook on Colab**
#### Method 2 Work both locally and Colab

##### Step 1 — Generate the dataset

```bash
python 1.generate_jds.py
python 2.generate_resumes.py
```

##### Step 2 — Generate reasoning traces

```bash
export POE_API_KEY="your_key_here"
python 3.generate_traces.py
```

The script generates traces for all pairs with retry logic and outputs `instruction_dataset.jsonl`.

##### Step 3 — Fine-tune the model

Open `HR_Agent.ipynb` to fine tune in Google Colab with a T4 GPU runtime. Upload `instruction_dataset.jsonl`. Run **only** the cells which are after **generate_traces**. The LoRA adapter saves to `hr_evaluator_lora/`.

**Very Important Note**: Since i have worked on Google Colab not locally due to hardware limitations like for this model you will need a RTX3080 or 4080 so if you are going to train the model locally you will need to download and take all needed cells from  the `HR_Agent.ipynb` and run it locally adapting you GPU to it


##### Step 4 — Run inference

```python
from 4.rag_evaluator import JDIndex, load_model, evaluate

jd_index         = JDIndex("jd_dataset.json")
model, tokenizer = load_model("hr_evaluator_lora")

result = evaluate(resume_text, model, tokenizer, jd_index, target_role="Data Scientist")
print(result["evaluation"])
```

##### Step 5 — Batch evaluation from CSV

```bash
# CSV must have columns: id, name, age, CV
python batch_evaluator.py --csv candidates.csv --role "Data Scientist" --top_k 3
```

Outputs ranked results to the console and saves `evaluation_results.csv`.

---

## Example Output

**NOTE**: The dataset i used were found on the internet so the resume wasn't that deep if you look at the `HR_Agent.ipynb` you will find that most got a score of 5. A real dataset with resumes will score much better hopefully

```
Rank #1
  Name       : Ava Thomas  (age 23)
  Score      : 55 / 100
  Decision   : maybe
  Matched JD : Junior Data Scientist
  Strengths  :
    + Direct experience with Azure ML and DVC
    + Proficiency in core scientific Python libraries (SciPy, Seaborn)
    + Relevant domain knowledge in fraud detection
  Weaknesses :
    - Missing explicit mention of years of experience
    - No evidence of feature engineering or hypothesis testing skills
    - Lack of preferred tools like Plotly or MLflow

Rank #2
  Name       : Emily Johnson  (age 22)
  Score      : 50 / 100
  Decision   : no
...
    - No evidence of feature engineering or DVC usage
    - Lack of experience with preferred tools like Plotly or MLflow
...
---
```

## Key Design Decisions

**Why synthetic data instead of real resumes?** Real resumes have noise, inconsistent formatting, and **privacy concerns**. Synthetic data lets you control the exact signal-to-noise ratio each archetype produces, which is essential for training a model to reason rather than pattern-match.

**Why chain-of-thought traces as training output?** Training on just the final JSON score produces a model that outputs a number without justification. Training on the full reasoning trace produces a model that earns its score step by step, making its decisions auditable and correctable.

**Why QLoRA on a 7B model instead of a smaller model?** The task requires multi-step reasoning and structured output simultaneously. Models below 7B parameters tend to lose coherence across the three evaluation steps. The 7B model with QLoRA fits on a free T4 and produces consistent structured reasoning.

**Why FAISS over a vector database?** For a dataset of 36–1000 JDs, FAISS in-memory is faster to set up, has zero infrastructure overhead, and performs identically to a hosted vector database at this scale.

---

## Limitations

- The model was trained on synthetic resumes generated from fixed skill banks. Real-world resumes contain varied phrasing, implicit skill signals, and non-standard formatting that may reduce scoring accuracy.
- The scoring rubric is hardcoded at 50/20/20/10. Different organizations weight required vs preferred skills differently — the rubric should be treated as a starting point, not a universal standard.
- Retrieval quality degrades when a resume has sparse technical content. Providing a target role explicitly is strongly recommended in production use.
- Training set size (216 examples) is sufficient for task-specific behavior but limits generalization across very unusual candidate profiles.

---

## What This Project Taught

Building this end to end covers the full ML engineering loop: structured data generation, label engineering, prompt-driven synthetic trace creation, instruction-tuning format design, QLoRA fine-tuning constraints, embedding-based retrieval, and batch inference pipeline design. Each component has a direct dependency on the one before it — changing the scoring rubric in `generate_resumes.py` propagates through the traces, the training signal, and the model's learned behavior.

## What is next?

For this to be an HR Agent, How?

```
User prompt: "Post a Data Scientist role and evaluate applicants"
        ↓
Agent posts job to LinkedIn/job board (tool call)
        ↓
Agent monitors and collects incoming CVs (tool call)
        ↓
Agent runs each CV through the evaluator (your current model)
        ↓
Agent shortlists top candidates and drafts interview invitations (tool call)
        ↓
Agent reports summary back to user
```

- A job posting tool (LinkedIn API, or simpler — just an email or Google Form)
- A CV collection tool (email inbox reader, or an applicant form)
- An orchestration framework like **LangChain** or **LlamaIndex** to chain the tools together
- The fine-tuned evaluator sitting as one node inside that chain

