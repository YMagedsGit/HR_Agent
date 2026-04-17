"""
Resume Generation Script
========================
Generates synthetic candidate resumes paired with Job Description IDs.
Each resume is built against a specific JD using a controlled archetype
that determines HOW skills are sampled — this is what gives the model
a learnable scoring signal rather than random noise.

Reads : jd_dataset.json  (output of generate_jds.py)
Writes: resume_dataset.json
        resume_jd_pairs.json   <- the actual training pairs

Usage:
    python generate_resumes.py

Study the ARCHETYPE_CONFIGS section carefully before running.
The numbers there will directly influence your model's scoring behavior.
"""

import json
import random
from copy import deepcopy

random.seed(99)

# ─────────────────────────────────────────────────────────────────
# ARCHETYPE CONFIGS
#
# Each archetype defines:
#   required_coverage  : fraction of JD required_skills to include
#   preferred_coverage : fraction of JD preferred_skills to include
#   exp_offset         : years added/subtracted from JD experience range
#   noise_skills       : whether to inject skills NOT in the JD
#   target_score_range : approximate score this archetype should produce
#
# These ranges are intentionally overlapping at the edges — real
# candidates don't fall into perfect buckets, and you want the model
# to learn to score from the content, not from an archetype label.
# ─────────────────────────────────────────────────────────────────

ARCHETYPE_CONFIGS = {
    "strong_match": {
        "required_coverage":  (0.80, 1.00),
        "preferred_coverage": (0.50, 0.80),
        "exp_offset":         (0, 1),        # within or slightly above JD range
        "noise_skills":       False,
        "target_score_range": (78, 95),
        "target_decision":    "strong_yes",
        "description": "Candidate who clearly meets the bar — high required coverage, solid preferred overlap.",
    },
    "partial_match": {
        "required_coverage":  (0.40, 0.65),
        "preferred_coverage": (0.30, 0.55),
        "exp_offset":         (0, 0),
        "noise_skills":       True,
        "target_score_range": (45, 65),
        "target_decision":    "maybe",
        "description": "Candidate with real gaps in required skills — experience fits but coverage is incomplete.",
    },
    "overqualified": {
        "required_coverage":  (0.70, 0.90),
        "preferred_coverage": (0.60, 0.90),
        "exp_offset":         (3, 6),        # significantly more experience than JD asks for
        "noise_skills":       False,
        "target_score_range": (50, 70),
        "target_decision":    "maybe",
        "description": "Technically strong but overexperienced — often a retention risk or role misfit.",
    },
    "underqualified": {
        "required_coverage":  (0.20, 0.45),
        "preferred_coverage": (0.10, 0.30),
        "exp_offset":         (-2, -1),      # less experience than JD minimum
        "noise_skills":       True,
        "target_score_range": (10, 35),
        "target_decision":    "no",
        "description": "Candidate who is too early in their career — missing both skills and experience.",
    },
    "red_herring": {
        "required_coverage":  (0.10, 0.30),  # very few required skills
        "preferred_coverage": (0.70, 1.00),  # but lots of preferred skills
        "exp_offset":         (0, 1),
        "noise_skills":       True,
        "target_score_range": (20, 42),
        "target_decision":    "no",
        "description": (
            "The most important archetype. Looks impressive on surface "
            "(many preferred skills, good experience) but is missing most "
            "required skills. Teaches the model that preferred skills "
            "cannot compensate for required skill gaps."
        ),
    },
    "career_switcher": {
        "required_coverage":  (0.40, 0.65),
        "preferred_coverage": (0.20, 0.45),
        "exp_offset":         (0, 2),
        "noise_skills":       True,          # noise = skills from adjacent domain
        "target_score_range": (38, 58),
        "target_decision":    "maybe",
        "description": (
            "Candidate transitioning from an adjacent domain. Has years of "
            "experience but in a different role. Some transferable skills, "
            "many gaps. The model should learn this is a 'maybe' not a 'no'."
        ),
    },
}

# ─────────────────────────────────────────────────────────────────
# NOISE SKILL POOLS
# Skills that can appear on a resume but are NOT in any JD skill bank.
# Injecting these tests whether the model ignores irrelevant signals.
# ─────────────────────────────────────────────────────────────────

NOISE_SKILLS = {
    "generic_tech": [
        "Microsoft Excel", "Google Sheets", "Slack", "Jira", "Confluence",
        "Trello", "Notion", "Zoom", "PowerPoint", "Google Workspace",
    ],
    "adjacent_ds": [
        "MATLAB", "SAS", "SPSS", "Stata", "Crystal Reports",
        "MicroStrategy", "QlikView", "Business Objects",
    ],
    "adjacent_eng": [
        "C++", "Ruby", "PHP", "Perl", "Cobol", "Assembly", "Fortran",
        "WordPress", "Shopify", "Magento",
    ],
    "soft_buzzwords": [
        "results-driven", "team player", "self-starter", "proactive",
        "detail-oriented", "fast learner", "passion for innovation",
    ],
}

# ─────────────────────────────────────────────────────────────────
# EDUCATION POOL
# ─────────────────────────────────────────────────────────────────

EDUCATION_POOL = [
    {"degree": "BSc", "field": "Computer Science"},
    {"degree": "BSc", "field": "Software Engineering"},
    {"degree": "BSc", "field": "Information Systems"},
    {"degree": "BSc", "field": "Mathematics"},
    {"degree": "BSc", "field": "Statistics"},
    {"degree": "MSc", "field": "Computer Science"},
    {"degree": "MSc", "field": "Data Science"},
    {"degree": "MSc", "field": "Machine Learning"},
    {"degree": "MSc", "field": "Software Engineering"},
    {"degree": "PhD", "field": "Computer Science"},
    {"degree": "PhD", "field": "Statistics"},
    {"degree": "Bootcamp", "field": "Software Development"},
    {"degree": "Bootcamp", "field": "Data Science"},
    {"degree": "Self-taught", "field": "N/A"},
]

# ─────────────────────────────────────────────────────────────────
# PAST ROLE POOL (per role family)
# ─────────────────────────────────────────────────────────────────

PAST_ROLES = {
    "Data Scientist": [
        "Data Analyst", "Junior Data Scientist", "Research Analyst",
        "Business Intelligence Analyst", "Statistician",
        "Machine Learning Engineer", "Quantitative Analyst",
    ],
    "Backend Engineer": [
        "Junior Software Engineer", "Software Developer", "API Developer",
        "Full Stack Developer", "Platform Engineer",
        "Systems Engineer", "Integration Engineer",
    ],
    "ML Engineer": [
        "Data Scientist", "Software Engineer", "Research Engineer",
        "AI Engineer", "MLOps Engineer", "Platform Engineer",
    ],
    "Frontend Engineer": [
        "Junior Frontend Developer", "UI Developer", "Web Developer",
        "Full Stack Developer", "UX Engineer",
    ],
    "DevOps Engineer": [
        "Systems Administrator", "Infrastructure Engineer", "SRE",
        "Cloud Engineer", "Build Engineer", "Release Engineer",
    ],
    "Data Engineer": [
        "Data Analyst", "ETL Developer", "Database Administrator",
        "Analytics Engineer", "Business Intelligence Engineer",
        "Software Engineer", "Backend Engineer",
    ],
}

DOMAIN_EXPERIENCE_POOL = [
    "fintech", "healthtech", "e-commerce", "saas", "media",
    "logistics", "edtech", "retail", "gaming", "telecom",
]

# ─────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────

def sample_fraction(lst, fraction_range):
    """Sample a fraction of a list using a range (min_frac, max_frac)."""
    frac = random.uniform(*fraction_range)
    n    = max(1, round(len(lst) * frac))
    return random.sample(lst, min(n, len(lst)))


def inject_noise(archetype_key, n=3):
    """Return n random noise skills appropriate for the archetype."""
    if archetype_key in ("red_herring", "career_switcher"):
        pool = NOISE_SKILLS["generic_tech"] + NOISE_SKILLS["soft_buzzwords"]
    elif archetype_key == "underqualified":
        pool = NOISE_SKILLS["generic_tech"] + NOISE_SKILLS["adjacent_ds"]
    else:
        pool = NOISE_SKILLS["generic_tech"]
    return random.sample(pool, min(n, len(pool)))


def compute_years_experience(jd, exp_offset):
    """
    Derive candidate years of experience from the JD range + offset.
    Clamp to [0, 20].
    """
    jd_min = jd["experience_years"]["min"]
    jd_max = jd["experience_years"]["max"]
    offset = random.randint(*exp_offset)
    base   = random.randint(jd_min, jd_max)
    return max(0, min(20, base + offset))


def approximate_score(jd, resume_skills, years_exp):
    """
    Compute an approximate training score using the rubric:
      Required skills coverage : 50 pts
      Preferred skills coverage : 20 pts
      Experience fit            : 20 pts
      Noise penalty             : up to -5 pts (proxy for red herring detection)

    This score is a LABEL for the training data, NOT model inference.
    The model will learn to reproduce this rubric from the text.
    """
    req      = set(jd["required_skills"])
    pref     = set(jd["preferred_skills"])
    skills   = set(resume_skills)

    req_hit  = len(req & skills) / len(req) if req else 0
    pref_hit = len(pref & skills) / len(pref) if pref else 0

    # Experience fit: full points if within range, penalized otherwise
    jd_min = jd["experience_years"]["min"]
    jd_max = jd["experience_years"]["max"]
    if jd_min <= years_exp <= jd_max + 1:
        exp_score = 20
    elif years_exp < jd_min:
        gap       = jd_min - years_exp
        exp_score = max(0, 20 - gap * 5)
    else:
        # Overqualified — mild penalty
        gap       = years_exp - (jd_max + 1)
        exp_score = max(8, 20 - gap * 2)

    # Domain relevance: 10 pts if JD domain appears in candidate domains
    domain_score = 10 if jd["domain"] in resume_skills else 5

    raw = (req_hit * 50) + (pref_hit * 20) + exp_score + domain_score
    return min(100, round(raw))


def score_to_decision(score):
    if score >= 75:
        return "strong_yes"
    elif score >= 58:
        return "interview"
    elif score >= 38:
        return "maybe"
    else:
        return "no"


def derive_strengths_weaknesses(jd, resume_skills, years_exp):
    req    = set(jd["required_skills"])
    pref   = set(jd["preferred_skills"])
    skills = set(resume_skills)

    matched_req  = sorted(req & skills)
    missing_req  = sorted(req - skills)
    matched_pref = sorted(pref & skills)

    strengths   = []
    weaknesses  = []

    if matched_req:
        strengths.append(f"Covers {len(matched_req)}/{len(req)} required skills: {', '.join(matched_req[:4])}")
    if matched_pref:
        strengths.append(f"Matches {len(matched_pref)} preferred skills including {', '.join(matched_pref[:3])}")

    jd_min = jd["experience_years"]["min"]
    jd_max = jd["experience_years"]["max"]
    if jd_min <= years_exp <= jd_max + 1:
        strengths.append(f"{years_exp} years of experience aligns with the role requirement ({jd_min}–{jd_max} yrs)")
    elif years_exp < jd_min:
        weaknesses.append(f"Only {years_exp} years of experience; role requires {jd_min}–{jd_max} years")
    else:
        weaknesses.append(f"{years_exp} years may be overqualified for this {jd['seniority']}-level role")

    if missing_req:
        weaknesses.append(f"Missing {len(missing_req)} required skills: {', '.join(missing_req[:4])}")

    if not strengths:
        strengths = ["Some transferable skills present"]
    if not weaknesses:
        weaknesses = ["No significant gaps identified"]

    return strengths, weaknesses


# ─────────────────────────────────────────────────────────────────
# RESUME BUILDER
# ─────────────────────────────────────────────────────────────────

def build_resume(jd, archetype_key, resume_id):
    cfg = ARCHETYPE_CONFIGS[archetype_key]

    # 1. Sample skills from JD pools
    req_sample  = sample_fraction(jd["required_skills"],  cfg["required_coverage"])
    pref_sample = sample_fraction(jd["preferred_skills"], cfg["preferred_coverage"])

    # 2. Optionally inject noise
    noise = inject_noise(archetype_key, n=random.randint(2, 4)) if cfg["noise_skills"] else []

    # 3. Combine — deduplicate
    all_skills = list(dict.fromkeys(req_sample + pref_sample + noise))

    # 4. Experience
    years_exp = compute_years_experience(jd, cfg["exp_offset"])

    # 5. Education — weight toward degree for junior roles
    if jd["seniority"] == "junior":
        edu = random.choice([e for e in EDUCATION_POOL if e["degree"] in ("BSc", "MSc", "Bootcamp")])
    else:
        edu = random.choice(EDUCATION_POOL)

    # 6. Past roles — pick 1–3 from the role family
    role_history = random.sample(PAST_ROLES.get(jd["role"], ["Software Engineer"]),
                                 k=min(random.randint(1, 3), len(PAST_ROLES.get(jd["role"], []))))

    # 7. Domain experience
    candidate_domains = [jd["domain"]] if random.random() > 0.4 else random.sample(DOMAIN_EXPERIENCE_POOL, 2)

    # 8. Scoring
    score    = approximate_score(jd, all_skills + candidate_domains, years_exp)
    decision = score_to_decision(score)
    strengths, weaknesses = derive_strengths_weaknesses(jd, all_skills, years_exp)

    resume = {
        "resume_id":         resume_id,
        "archetype":         archetype_key,
        "target_jd_id":      jd["job_id"],
        "years_experience":  years_exp,
        "skills":            all_skills,
        "education":         edu,
        "past_roles":        role_history,
        "domain_experience": candidate_domains,
    }

    label = {
        "resume_id": resume_id,
        "jd_id":     jd["job_id"],
        "archetype": archetype_key,
        "score":     score,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "decision":  decision,
    }

    return resume, label


# ─────────────────────────────────────────────────────────────────
# PAIR BUILDER
# This is what feeds the LLM in the next step.
# One pair = one JD + one Resume + one structured label.
# ─────────────────────────────────────────────────────────────────

def build_pair(jd, resume, label):
    jd_text = f"""
Job Title: {jd['title']}
Company Context: {jd['company_context']}
Experience Required: {jd['experience_years']['min']}–{jd['experience_years']['max']} years
Required Skills: {', '.join(jd['required_skills'])}
Preferred Skills: {', '.join(jd['preferred_skills'])}
Nice to Have: {', '.join(jd['nice_to_have'])}
Responsibilities: {'; '.join(jd['responsibilities'])}
""".strip()

    resume_text = f"""
Years of Experience: {resume['years_experience']}
Education: {resume['education']['degree']} in {resume['education']['field']}
Past Roles: {', '.join(resume['past_roles'])}
Domain Experience: {', '.join(resume['domain_experience'])}
Skills: {', '.join(resume['skills'])}
""".strip()

    return {
        "pair_id":     f"PAIR_{resume['resume_id']}_{jd['job_id']}",
        "jd_id":       jd["job_id"],
        "resume_id":   resume["resume_id"],
        "archetype":   resume["archetype"],
        "jd_text":     jd_text,
        "resume_text": resume_text,
        "label":       label,
    }


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    with open("jd_dataset.json") as f:
        jds = json.load(f)

    archetypes      = list(ARCHETYPE_CONFIGS.keys())
    all_resumes     = []
    all_labels      = []
    all_pairs       = []
    resume_counter  = 1

    # Strategy:
    # Each JD gets one resume per archetype = 6 resumes per JD
    # 36 JDs × 6 archetypes = 216 pairs total
    # This is enough for a task-specific QLoRA fine-tune on Qwen-2.5-7B

    for jd in jds:
        for archetype in archetypes:
            rid    = f"RES_{resume_counter:04d}"
            resume, label = build_resume(jd, archetype, rid)
            pair   = build_pair(jd, resume, label)

            all_resumes.append(resume)
            all_labels.append(label)
            all_pairs.append(pair)
            resume_counter += 1

    with open("resume_dataset.json", "w") as f:
        json.dump(all_resumes, f, indent=2)

    with open("resume_jd_pairs.json", "w") as f:
        json.dump(all_pairs, f, indent=2)

    # ── Summary ──
    from collections import Counter
    arch_counts = Counter(p["archetype"] for p in all_pairs)
    dec_counts  = Counter(p["label"]["decision"] for p in all_pairs)
    scores      = [p["label"]["score"] for p in all_pairs]

    print(f"\nGenerated {len(all_pairs)} resume-JD pairs")
    print(f"  Resumes   : {len(all_resumes)}")
    print(f"  Score range: {min(scores)} – {max(scores)}")
    print(f"  Avg score  : {round(sum(scores)/len(scores), 1)}")

    print("\nBy archetype:")
    for k, v in arch_counts.items():
        print(f"  {k:<20} {v}")

    print("\nBy decision:")
    for k, v in sorted(dec_counts.items()):
        print(f"  {k:<15} {v}")

    print("\nFiles written:")
    print("  resume_dataset.json   — raw resumes")
    print("  resume_jd_pairs.json  — paired training data with labels")

    # ── Print one example pair so you can inspect it ──
    print("\n" + "="*60)
    print("EXAMPLE PAIR (red_herring archetype):")
    print("="*60)
    example = next(p for p in all_pairs if p["archetype"] == "red_herring")
    print(f"\nJD:\n{example['jd_text']}")
    print(f"\nResume:\n{example['resume_text']}")
    print(f"\nLabel:\n{json.dumps(example['label'], indent=2)}")


if __name__ == "__main__":
    main()
