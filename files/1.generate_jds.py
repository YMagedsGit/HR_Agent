"""
JD Generation Script
====================
Generates synthetic Job Descriptions across roles, seniority levels,
and domains for the Resume-JD Evaluator fine-tuning dataset.

Output: jd_dataset.json  (list of JD dicts)
        jd_dataset.jsonl (one JD per line, for LLM prompting)

Usage:
    python generate_jds.py
"""

import json
import random
import itertools
from datetime import datetime

random.seed(42)

# ─────────────────────────────────────────────
# 1.  SKILL BANKS  (per role)
# ─────────────────────────────────────────────

SKILL_BANKS = {
    "Data Scientist": {
        "core": [
            "Python", "R", "SQL", "statistical modeling", "hypothesis testing",
            "A/B testing", "regression analysis", "classification", "clustering",
            "time-series forecasting", "feature engineering", "data cleaning",
            "exploratory data analysis", "probability theory", "linear algebra",
        ],
        "frameworks": [
            "scikit-learn", "pandas", "NumPy", "Matplotlib", "Seaborn",
            "XGBoost", "LightGBM", "PyTorch", "TensorFlow", "Keras",
            "statsmodels", "SciPy", "Plotly", "Hugging Face Transformers",
        ],
        "tools": [
            "Jupyter Notebook", "MLflow", "Weights & Biases", "DVC",
            "Apache Spark", "Hadoop", "Airflow", "dbt", "Tableau", "Power BI",
            "Google BigQuery", "Snowflake", "AWS SageMaker", "Azure ML",
        ],
        "soft": [
            "strong communication of technical findings",
            "stakeholder presentation",
            "cross-functional collaboration",
            "problem decomposition",
        ],
    },

    "Backend Engineer": {
        "core": [
            "Python", "Java", "Go", "Node.js", "REST API design",
            "GraphQL", "microservices architecture", "SQL", "NoSQL",
            "system design", "concurrency", "caching strategies",
            "authentication & authorization", "message queues", "event-driven architecture",
        ],
        "frameworks": [
            "FastAPI", "Django", "Flask", "Spring Boot", "Express.js",
            "gRPC", "Celery", "SQLAlchemy", "Hibernate", "NestJS",
        ],
        "tools": [
            "PostgreSQL", "MySQL", "MongoDB", "Redis", "Kafka", "RabbitMQ",
            "Docker", "Kubernetes", "AWS", "GCP", "Azure", "Terraform",
            "CI/CD pipelines", "GitHub Actions", "Prometheus", "Grafana",
        ],
        "soft": [
            "code review discipline",
            "technical documentation",
            "incident response",
            "agile/scrum collaboration",
        ],
    },

    "ML Engineer": {
        "core": [
            "Python", "machine learning", "model deployment", "MLOps",
            "model optimization", "quantization", "ONNX", "TensorRT",
            "distributed training", "GPU programming", "data pipelines",
            "feature stores", "model monitoring", "A/B testing for ML",
        ],
        "frameworks": [
            "PyTorch", "TensorFlow", "Hugging Face", "Ray", "Triton",
            "LangChain", "scikit-learn", "XGBoost", "ONNX Runtime", "vLLM",
        ],
        "tools": [
            "Kubernetes", "Docker", "MLflow", "Weights & Biases", "DVC",
            "Apache Spark", "Airflow", "AWS SageMaker", "Vertex AI",
            "Prometheus", "Grafana", "FastAPI", "Kafka",
        ],
        "soft": [
            "research-to-production translation",
            "cross-team collaboration with data scientists",
            "cost optimization mindset",
            "documentation of experiments",
        ],
    },

    "Frontend Engineer": {
        "core": [
            "JavaScript", "TypeScript", "HTML5", "CSS3",
            "responsive design", "accessibility (WCAG)", "web performance optimization",
            "cross-browser compatibility", "component architecture",
            "state management", "REST API integration", "GraphQL clients",
        ],
        "frameworks": [
            "React", "Next.js", "Vue.js", "Nuxt", "Angular",
            "Tailwind CSS", "styled-components", "Redux", "Zustand",
            "React Query", "Storybook", "Vitest", "Playwright",
        ],
        "tools": [
            "Webpack", "Vite", "ESLint", "Prettier", "Figma",
            "Git", "CI/CD", "Vercel", "Netlify", "Chrome DevTools",
            "Lighthouse", "Sentry", "PostCSS",
        ],
        "soft": [
            "design collaboration",
            "pixel-perfect implementation",
            "user empathy",
            "agile iteration",
        ],
    },

    "DevOps Engineer": {
        "core": [
            "Linux administration", "bash scripting", "infrastructure as code",
            "CI/CD design", "container orchestration", "networking fundamentals",
            "security hardening", "disaster recovery planning",
            "cost optimization", "SLO/SLA management", "incident management",
        ],
        "frameworks": [
            "Terraform", "Ansible", "Helm", "ArgoCD", "Jenkins",
            "GitHub Actions", "GitLab CI", "Packer", "Pulumi",
        ],
        "tools": [
            "Kubernetes", "Docker", "AWS", "GCP", "Azure",
            "Prometheus", "Grafana", "ELK Stack", "Datadog",
            "Vault", "Consul", "Istio", "Nginx", "Postgres",
        ],
        "soft": [
            "on-call discipline",
            "runbook writing",
            "cross-team infrastructure support",
            "root-cause analysis",
        ],
    },

    "Data Engineer": {
        "core": [
            "Python", "SQL", "ETL/ELT pipeline design", "data modeling",
            "data warehousing", "batch processing", "stream processing",
            "data quality assurance", "schema design", "partitioning strategies",
        ],
        "frameworks": [
            "Apache Spark", "Apache Kafka", "Apache Flink", "dbt",
            "Airflow", "Prefect", "Dagster", "pandas", "PySpark",
        ],
        "tools": [
            "Snowflake", "BigQuery", "Redshift", "PostgreSQL", "MySQL",
            "Delta Lake", "Apache Iceberg", "AWS Glue", "Fivetran",
            "Looker", "dbt Cloud", "Databricks", "Terraform",
        ],
        "soft": [
            "data governance mindset",
            "documentation of pipelines",
            "collaboration with analysts and data scientists",
            "reliability engineering",
        ],
    },
}

# ─────────────────────────────────────────────
# 2.  SENIORITY CONFIGS
# ─────────────────────────────────────────────

SENIORITY = {
    "junior": {
        "experience_years": {"min": 0, "max": 2},
        "required_skill_count": {"core": 3, "frameworks": 2, "tools": 2},
        "preferred_skill_count": {"core": 2, "frameworks": 2, "tools": 2},
        "education_required": True,
        "leadership": False,
        "complexity_descriptors": [
            "well-defined tasks with mentorship",
            "contributing to existing codebases",
            "learning best practices",
        ],
    },
    "mid": {
        "experience_years": {"min": 3, "max": 5},
        "required_skill_count": {"core": 5, "frameworks": 3, "tools": 3},
        "preferred_skill_count": {"core": 3, "frameworks": 2, "tools": 3},
        "education_required": False,
        "leadership": False,
        "complexity_descriptors": [
            "owning features end-to-end",
            "mentoring juniors",
            "cross-team collaboration",
        ],
    },
    "senior": {
        "experience_years": {"min": 6, "max": 10},
        "required_skill_count": {"core": 6, "frameworks": 4, "tools": 4},
        "preferred_skill_count": {"core": 4, "frameworks": 3, "tools": 3},
        "education_required": False,
        "leadership": True,
        "complexity_descriptors": [
            "system-level design decisions",
            "technical leadership",
            "setting engineering standards",
            "driving roadmap decisions",
        ],
    },
}

# ─────────────────────────────────────────────
# 3.  DOMAIN CONFIGS
# ─────────────────────────────────────────────

DOMAINS = {
    "fintech": {
        "context": "financial technology company processing millions of transactions daily",
        "domain_skills": ["fraud detection", "regulatory compliance (PCI-DSS)", "real-time processing"],
        "nice_to_have": ["knowledge of SWIFT", "experience with payment gateways"],
    },
    "healthtech": {
        "context": "digital health platform serving patients and clinicians",
        "domain_skills": ["HIPAA compliance", "EHR integration", "patient data privacy"],
        "nice_to_have": ["HL7/FHIR experience", "clinical workflow understanding"],
    },
    "e-commerce": {
        "context": "high-traffic e-commerce platform with global operations",
        "domain_skills": ["recommendation systems", "inventory optimization", "search relevance"],
        "nice_to_have": ["experience with Elasticsearch", "personalization algorithms"],
    },
    "saas": {
        "context": "B2B SaaS company building developer tools",
        "domain_skills": ["multi-tenancy architecture", "API-first design", "usage metering"],
        "nice_to_have": ["open-source contributions", "developer experience (DX) mindset"],
    },
    "media": {
        "context": "digital media company with content delivery at scale",
        "domain_skills": ["content delivery networks", "streaming pipelines", "engagement metrics"],
        "nice_to_have": ["experience with ad-tech", "real-time analytics"],
    },
    "logistics": {
        "context": "supply chain and logistics platform optimizing global shipping",
        "domain_skills": ["route optimization", "IoT data integration", "geospatial analysis"],
        "nice_to_have": ["knowledge of supply chain KPIs", "experience with ERP systems"],
    },
}

# ─────────────────────────────────────────────
# 4.  RESPONSIBILITY TEMPLATES
# ─────────────────────────────────────────────

RESPONSIBILITY_TEMPLATES = {
    "Data Scientist": {
        "junior": [
            "Assist in building and evaluating predictive models",
            "Perform exploratory data analysis on structured datasets",
            "Support A/B test design and result interpretation",
            "Maintain and document data science notebooks",
            "Work closely with senior data scientists on feature engineering",
        ],
        "mid": [
            "Own end-to-end model development from problem framing to deployment",
            "Design and analyze A/B experiments to drive business decisions",
            "Collaborate with engineering to productionize models",
            "Develop data pipelines for model training and evaluation",
            "Communicate findings to non-technical stakeholders",
        ],
        "senior": [
            "Define the data science roadmap for a product area",
            "Lead cross-functional ML initiatives from conception to production",
            "Establish modeling standards and review practices",
            "Mentor mid-level and junior data scientists",
            "Engage with leadership to translate business problems into ML solutions",
        ],
    },
    "Backend Engineer": {
        "junior": [
            "Build and maintain REST API endpoints under senior guidance",
            "Write unit tests and contribute to integration test suites",
            "Participate in code reviews and apply feedback",
            "Debug production issues with team support",
            "Contribute to technical documentation",
        ],
        "mid": [
            "Design and implement scalable microservices",
            "Own backend systems for one or more product features",
            "Drive performance optimization and bottleneck resolution",
            "Participate in on-call rotations and incident response",
            "Collaborate with frontend and DevOps teams on system integration",
        ],
        "senior": [
            "Lead system design for new platform capabilities",
            "Define backend architecture standards and best practices",
            "Drive technical decision-making in cross-team projects",
            "Mentor and grow a team of backend engineers",
            "Partner with product and engineering leadership on roadmap planning",
        ],
    },
    "ML Engineer": {
        "junior": [
            "Support deployment of ML models to staging environments",
            "Build data preprocessing pipelines under senior guidance",
            "Monitor model performance dashboards",
            "Write tests for ML training and inference code",
        ],
        "mid": [
            "Own the deployment and monitoring of ML models in production",
            "Build and maintain feature pipelines for model training",
            "Optimize model inference latency and throughput",
            "Collaborate with data scientists to bridge research and production",
        ],
        "senior": [
            "Design the end-to-end MLOps platform architecture",
            "Drive model efficiency initiatives (quantization, distillation)",
            "Establish ML engineering standards across teams",
            "Mentor ML engineers and guide technical decisions",
        ],
    },
    "Frontend Engineer": {
        "junior": [
            "Implement UI components from Figma designs",
            "Fix UI bugs and improve accessibility",
            "Write unit tests for React components",
            "Collaborate with designers and backend engineers",
        ],
        "mid": [
            "Own frontend architecture for product features",
            "Optimize web performance (LCP, FID, CLS)",
            "Drive accessibility (WCAG 2.1 AA) improvements",
            "Build reusable component libraries",
        ],
        "senior": [
            "Define frontend architecture strategy and tech stack decisions",
            "Lead performance and accessibility initiatives",
            "Mentor frontend engineers and conduct design reviews",
            "Collaborate with product leadership on technical feasibility",
        ],
    },
    "DevOps Engineer": {
        "junior": [
            "Maintain CI/CD pipelines and resolve build failures",
            "Assist with infrastructure provisioning using Terraform",
            "Monitor system health dashboards and escalate anomalies",
            "Document runbooks for common operational tasks",
        ],
        "mid": [
            "Design and manage Kubernetes clusters",
            "Build and own CI/CD workflows end-to-end",
            "Lead infrastructure cost optimization initiatives",
            "Participate in on-call and drive incident postmortems",
        ],
        "senior": [
            "Define infrastructure architecture for reliability and scale",
            "Lead platform engineering strategy",
            "Drive security hardening and compliance initiatives",
            "Mentor DevOps engineers and establish SRE culture",
        ],
    },
    "Data Engineer": {
        "junior": [
            "Build ETL pipelines under senior guidance",
            "Maintain existing data warehouse tables and schemas",
            "Write data quality checks for ingestion pipelines",
            "Document data lineage and transformation logic",
        ],
        "mid": [
            "Own end-to-end data pipelines from ingestion to serving",
            "Design and implement data models for analytics use cases",
            "Optimize pipeline performance and cost",
            "Partner with data scientists and analysts to deliver clean datasets",
        ],
        "senior": [
            "Architect the data platform strategy (lakehouse, warehouse)",
            "Define data modeling and governance standards",
            "Lead migration of legacy data systems",
            "Mentor data engineers and drive data culture across teams",
        ],
    },
}

# ─────────────────────────────────────────────
# 5.  JD BUILDER
# ─────────────────────────────────────────────

def pick(lst, n):
    """Pick n unique items from list."""
    return random.sample(lst, min(n, len(lst)))

def build_jd(role, seniority_key, domain_key, jd_id):
    s_cfg   = SENIORITY[seniority_key]
    d_cfg   = DOMAINS[domain_key]
    b       = SKILL_BANKS[role]
    r_cfg   = s_cfg["required_skill_count"]
    p_cfg   = s_cfg["preferred_skill_count"]

    required_skills = (
        pick(b["core"],       r_cfg["core"]) +
        pick(b["frameworks"], r_cfg["frameworks"]) +
        pick(b["tools"],      r_cfg["tools"])
    )

    # Preferred cannot overlap with required
    remaining_core  = [x for x in b["core"]       if x not in required_skills]
    remaining_fw    = [x for x in b["frameworks"]  if x not in required_skills]
    remaining_tools = [x for x in b["tools"]       if x not in required_skills]

    preferred_skills = (
        pick(remaining_core,  p_cfg["core"]) +
        pick(remaining_fw,    p_cfg["frameworks"]) +
        pick(remaining_tools, p_cfg["tools"]) +
        pick(d_cfg["domain_skills"], min(2, len(d_cfg["domain_skills"])))
    )

    responsibilities = RESPONSIBILITY_TEMPLATES[role][seniority_key]

    nice_to_have = d_cfg["nice_to_have"] + pick(b["soft"], 2)

    education = []
    if s_cfg["education_required"]:
        education = ["BSc or equivalent in Computer Science, Engineering, or related field"]
    else:
        education = ["BSc preferred; equivalent experience accepted"]

    leadership_req = []
    if s_cfg["leadership"]:
        leadership_req = [
            "Prior experience mentoring or leading a technical team",
            "Demonstrated influence on system-level design decisions",
        ]

    return {
        "job_id":             jd_id,
        "title":              f"{seniority_key.capitalize()} {role}",
        "role":               role,
        "seniority":          seniority_key,
        "domain":             domain_key,
        "company_context":    d_cfg["context"],
        "experience_years":   s_cfg["experience_years"],
        "required_skills":    required_skills,
        "preferred_skills":   preferred_skills,
        "nice_to_have":       nice_to_have,
        "responsibilities":   responsibilities,
        "education":          education,
        "leadership_requirements": leadership_req,
        "generated_at":       datetime.utcnow().isoformat() + "Z",
    }

# ─────────────────────────────────────────────
# 6.  GENERATE DATASET
# ─────────────────────────────────────────────

def generate_dataset():
    roles      = list(SKILL_BANKS.keys())
    seniorities = list(SENIORITY.keys())
    domains    = list(DOMAINS.keys())

    # Every role × every seniority × one domain (rotated deterministically)
    domain_cycle = itertools.cycle(domains)
    jds = []
    counter = 1

    for role in roles:
        for seniority in seniorities:
            # Primary JD — one per (role, seniority)
            domain = next(domain_cycle)
            jd_id  = f"JD_{role[:3].upper()}_{seniority[:3].upper()}_{counter:03d}"
            jds.append(build_jd(role, seniority, domain, jd_id))
            counter += 1

            # Second JD — same role+seniority, different domain
            domain2 = next(domain_cycle)
            jd_id2  = f"JD_{role[:3].upper()}_{seniority[:3].upper()}_{counter:03d}"
            jds.append(build_jd(role, seniority, domain2, jd_id2))
            counter += 1

    return jds

# ─────────────────────────────────────────────
# 7.  WRITE OUTPUTS
# ─────────────────────────────────────────────

def main():
    jds = generate_dataset()

    with open("jd_dataset.json", "w") as f:
        json.dump(jds, f, indent=2)

    with open("jd_dataset.jsonl", "w") as f:
        for jd in jds:
            f.write(json.dumps(jd) + "\n")

    print(f"Generated {len(jds)} job descriptions")
    print(f"  Roles      : {len(SKILL_BANKS)}")
    print(f"  Seniorities: {len(SENIORITY)}")
    print(f"  Domains    : {len(DOMAINS)}")
    print(f"  Files      : jd_dataset.json  |  jd_dataset.jsonl")

    # Quick stat summary
    from collections import Counter
    role_counts = Counter(j["role"] for j in jds)
    sen_counts  = Counter(j["seniority"] for j in jds)
    dom_counts  = Counter(j["domain"] for j in jds)

    print("\nBy role:")
    for k, v in role_counts.items():
        print(f"  {k:<25} {v}")
    print("\nBy seniority:")
    for k, v in sen_counts.items():
        print(f"  {k:<10} {v}")
    print("\nBy domain:")
    for k, v in dom_counts.items():
        print(f"  {k:<15} {v}")

if __name__ == "__main__":
    main()
