from __future__ import annotations

import functools
import gc
import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from hungrier.config import TailorSettings
from hungrier.models import JobRecord
from hungrier.scoring.embeddings import build_job_embedding_text
from hungrier.tailor.bank import ResumeBank
from hungrier.tailor.renderer import extract_docx_text, render_docx

KNOWN_TECH_ALIASES: dict[str, list[str]] = {
    "Python": ["python"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript", "ts"],
    "C": ["c"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp"],
    "Go": ["golang"],
    "Rust": ["rust"],
    "Scala": ["scala"],
    "Kotlin": ["kotlin"],
    "Haskell": ["haskell"],
    "SQL": ["sql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "Oracle SQL": ["oracle sql", "pl/sql"],
    "SQLite": ["sqlite"],
    "MongoDB": ["mongodb", "mongo"],
    "Redis": ["redis"],
    "InfluxDB": ["influxdb"],
    "Elasticsearch": ["elasticsearch"],
    "PyTorch": ["pytorch"],
    "TensorFlow": ["tensorflow"],
    "Keras": ["keras"],
    "JAX": ["jax"],
    "NumPy": ["numpy"],
    "Pandas": ["pandas"],
    "Scikit-Learn": ["scikit-learn", "scikit learn", "sklearn"],
    "XGBoost": ["xgboost"],
    "LightGBM": ["lightgbm"],
    "Optuna": ["optuna"],
    "Matplotlib": ["matplotlib"],
    "OpenCV": ["opencv"],
    "Hugging Face": ["hugging face", "huggingface"],
    "LangChain": ["langchain"],
    "ONNX": ["onnx"],
    "MLflow": ["mlflow"],
    "Airflow": ["airflow", "apache airflow"],
    "dbt": ["dbt"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery"],
    "Databricks": ["databricks"],
    "Apache Kafka": ["apache kafka", "kafka"],
    "PySpark": ["pyspark", "spark (pyspark)", "apache spark", "spark sql", "spark streaming"],
    "Hadoop": ["hadoop"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"],
    "Ansible": ["ansible"],
    "AWS": ["aws", "amazon web services"],
    "GCP": ["gcp", "google cloud"],
    "Azure": ["azure"],
    "Linux": ["linux"],
    "Bash": ["bash", "shell scripting"],
    "Git": ["git"],
    "GitLab CI/CD": ["gitlab ci/cd", "gitlab ci"],
    "GitHub Actions": ["github actions"],
    "Jenkins": ["jenkins"],
    "CI/CD": ["ci/cd", "cicd"],
    "Grafana": ["grafana"],
    "Prometheus": ["prometheus"],
    "FastAPI": ["fastapi"],
    "Django": ["django"],
    "Flask": ["flask"],
    "Spring Boot": ["spring boot", "spring framework", "spring mvc"],
    "Node.js": ["node.js", "nodejs"],
    "React": ["react", "reactjs"],
    "Next.js": ["next.js", "nextjs"],
    "Vue.js": ["vue.js", "vuejs"],
    "Angular": ["angular"],
    "Supabase": ["supabase"],
    "REST APIs": ["rest api", "rest apis", "restful"],
    "GraphQL": ["graphql"],
    "gRPC": ["grpc"],
    "JUnit 5": ["junit 5", "junit5", "junit"],
    "pytest": ["pytest"],
    "Selenium": ["selenium"],
    "Playwright": ["playwright"],
    "Maven": ["maven"],
    "Gradle": ["gradle"],
    "TCP/UDP": ["tcp/udp", "tcp/ip"],
    "Transformers": ["transformers", "transformer"],
    "CNNs": ["cnns", "cnn", "convolutional neural"],
    "VAEs": ["vaes", "vae", "variational autoencoder"],
    "NLP": ["nlp", "natural language processing"],
    "Computer Vision": ["computer vision"],
    "Power BI": ["power bi"],
    "Tableau": ["tableau"],
}

_C_TERM_PATTERN = re.compile(
    r"(?<![a-z0-9_+#.-])"
    r"(?<!\bseries\s)(?<!\boption\s)(?<!\bclass\s)(?<!\bgrade\s)"
    r"(?<!\bpart\s)(?<!\bsection\s)(?<!\btrack\s)(?<!\btier\s)(?<!\bvitamin\s)"
    r"c"
    r"(?:(?<!\(c)|(?!\)))"
    r"(?!-(?:suite|level)\b)"
    r"(?![a-z0-9_+#])"
)


@dataclass(frozen=True)
class _CompiledTaxonomy:
    alias_to_canonical: dict[str, str]
    patterns: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...]


def _compile_alias_pattern(alias: str) -> re.Pattern[str]:
    if alias == "c":
        return _C_TERM_PATTERN
    return re.compile(rf"(?<![a-z0-9_+#.]){re.escape(alias)}(?![a-z0-9_+#])")


@functools.lru_cache(maxsize=64)
def _get_compiled_taxonomy(
    bank_skills: tuple[str, ...],
    extra_terms: tuple[str, ...],
) -> _CompiledTaxonomy:
    taxonomy: dict[str, list[str]] = {
        canonical: list(aliases) for canonical, aliases in KNOWN_TECH_ALIASES.items()
    }
    alias_to_canonical: dict[str, str] = {}
    for canonical, aliases in taxonomy.items():
        alias_to_canonical[canonical.lower()] = canonical
        for alias in aliases:
            alias_to_canonical[alias.lower()] = canonical

    for raw in (*bank_skills, *extra_terms):
        cleaned = raw.strip()
        if not cleaned or len(cleaned) > 40:
            continue
        key = cleaned.lower()
        if key in alias_to_canonical:
            continue
        taxonomy[cleaned] = [key]
        alias_to_canonical[key] = cleaned

    patterns = tuple(
        (
            canonical,
            tuple(
                _compile_alias_pattern(alias.strip().lower()) for alias in aliases if alias.strip()
            ),
        )
        for canonical, aliases in taxonomy.items()
    )
    return _CompiledTaxonomy(alias_to_canonical=alias_to_canonical, patterns=patterns)


def canonicalize_skill(term: str, bank: ResumeBank) -> str | None:
    cleaned = term.strip()
    if not cleaned:
        return None
    compiled = _get_compiled_taxonomy(tuple(bank.all_verified_skills()), ())
    return compiled.alias_to_canonical.get(cleaned.lower())


def find_mentioned_tech_terms(
    text: str,
    bank: ResumeBank,
    extra_terms: list[str] | None = None,
) -> list[str]:
    compiled = _get_compiled_taxonomy(tuple(bank.all_verified_skills()), tuple(extra_terms or ()))
    lowered = text.lower()
    return [
        canonical
        for canonical, alias_patterns in compiled.patterns
        if any(pattern.search(lowered) for pattern in alias_patterns)
    ]


def extract_jd_keywords(
    jd_text: str,
    bank: ResumeBank,
    extra_terms: list[str] | None = None,
) -> list[str]:
    return find_mentioned_tech_terms(jd_text, bank, extra_terms=extra_terms)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ATSAlignmentScore(BaseModel):
    score: int = Field(ge=0, le=100)
    keyword_coverage: float = Field(ge=0.0, le=1.0)
    semantic_raw: float
    semantic_norm: float = Field(ge=0.0, le=1.0)
    matched_in_cv: list[str] = Field(default_factory=list)
    missing_but_in_bank: list[str] = Field(default_factory=list)
    missing_from_bank: list[str] = Field(default_factory=list)

    @property
    def total_jd_keywords(self) -> int:
        return len(self.matched_in_cv) + len(self.missing_but_in_bank) + len(self.missing_from_bank)


class HybridATSScorer:
    def __init__(
        self,
        bank: ResumeBank,
        settings: TailorSettings,
        embedding_model: str = "BAAI/bge-m3",
        embedding_device: str = "cpu",
        model: Any | None = None,
    ) -> None:
        self.bank = bank
        self.settings = settings
        self.embedding_model = embedding_model
        self.embedding_device = embedding_device
        self._model = model
        self._owns_model = model is None
        self._jd_vec_cache: dict[str, np.ndarray] = {}

    def _ensure_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.embedding_model, device=self.embedding_device)
        return self._model

    def release_memory(self) -> None:
        self._jd_vec_cache.clear()
        if self._owns_model and self._model is not None:
            self._model = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _cosine_similarity(self, cv_text: str, jd_text: str) -> float:
        model = self._ensure_model()
        if self._owns_model:
            v2 = self._jd_vec_cache.get(jd_text)
            if v2 is None:
                v2 = np.asarray(
                    model.encode([jd_text], normalize_embeddings=True, show_progress_bar=False),
                    dtype=np.float32,
                )[0]
                self._jd_vec_cache[jd_text] = v2
            v1 = np.asarray(
                model.encode([cv_text], normalize_embeddings=True, show_progress_bar=False),
                dtype=np.float32,
            )[0]
        else:
            vecs = np.asarray(
                model.encode([cv_text, jd_text], normalize_embeddings=True),
                dtype=np.float32,
            )
            v1 = vecs[0]
            v2 = vecs[1]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom <= 1e-12:
            return 0.0
        return float(np.dot(v1, v2) / denom)

    def get_or_build_base_cv_text(
        self,
        template_path: Path,
        bank_path: Path,
        cache_path: Path,
    ) -> str:
        cache_key = f"v2:{_file_sha256(template_path)}:{_file_sha256(bank_path)}"
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and cached.get("key") == cache_key:
                    cached_text = cached.get("text")
                    if isinstance(cached_text, str) and cached_text.strip():
                        return cached_text
            except (OSError, json.JSONDecodeError):
                pass

        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_docx = Path(tmp_dir) / "base.docx"
            render_docx(template_path, self.bank.build_render_context(), temp_docx)
            base_text = extract_docx_text(temp_docx)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"key": cache_key, "text": base_text}, ensure_ascii=False),
            encoding="utf-8",
        )
        return base_text

    def score_cv_against_job(self, cv_text: str, job: JobRecord) -> ATSAlignmentScore:
        jd_text = build_job_embedding_text(job)
        extra_terms = (
            list(job.assessment.missing_required_skills) if job.assessment is not None else []
        )
        jd_keywords = extract_jd_keywords(jd_text, self.bank, extra_terms=extra_terms)
        cv_terms = set(find_mentioned_tech_terms(cv_text, self.bank, extra_terms=extra_terms))

        bank_canonical = {
            canonicalize_skill(skill, self.bank) or skill
            for skill in self.bank.all_verified_skills()
        }

        matched_in_cv: list[str] = []
        missing_but_in_bank: list[str] = []
        missing_from_bank: list[str] = []
        for kw in jd_keywords:
            if kw in cv_terms:
                matched_in_cv.append(kw)
            elif kw in bank_canonical:
                missing_but_in_bank.append(kw)
            else:
                missing_from_bank.append(kw)

        raw_cos = self._cosine_similarity(cv_text, jd_text)
        floor = self.settings.semantic_floor
        ceil = self.settings.semantic_ceil
        sem_norm = float(np.clip((raw_cos - floor) / (ceil - floor), 0.0, 1.0))

        kw_cov = len(matched_in_cv) / len(jd_keywords) if jd_keywords else sem_norm
        kw_confidence = min(1.0, len(jd_keywords) / 6.0) if jd_keywords else 0.0
        eff_kw_weight = self.settings.keyword_weight * kw_confidence
        eff_sem_weight = 1.0 - eff_kw_weight

        blended = (eff_kw_weight * kw_cov + eff_sem_weight * sem_norm) * 100.0
        score = int(round(max(0.0, min(100.0, blended))))

        return ATSAlignmentScore(
            score=score,
            keyword_coverage=round(kw_cov, 4),
            semantic_raw=round(raw_cos, 4),
            semantic_norm=round(sem_norm, 4),
            matched_in_cv=matched_in_cv,
            missing_but_in_bank=missing_but_in_bank,
            missing_from_bank=missing_from_bank,
        )
