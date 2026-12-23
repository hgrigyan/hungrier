from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class CourseworkItem(BaseModel):
    name: str
    tags: list[str] = Field(default_factory=list)


class ProjectBankEntry(BaseModel):
    id: str
    title: str
    context: str = ""
    period: str = ""
    url: str = ""
    in_base_cv: bool = False
    pinned: bool = False
    tags: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    base_bullets: list[str] = Field(default_factory=list)
    extra_facts: list[str] = Field(default_factory=list)

    def format_header(self) -> str:
        parts = [p.strip() for p in (self.title, self.context, self.period, self.url) if p.strip()]
        return " | ".join(parts)


class SkillGroupEntry(BaseModel):
    key: str
    label: str
    core: list[str] = Field(default_factory=list)
    bank: list[str] = Field(default_factory=list)

    def all_skills(self) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for item in [*self.core, *self.bank]:
            key = item.strip().lower()
            if key and key not in seen:
                seen.add(key)
                result.append(item.strip())
        return result


class ResumeBank(BaseModel):
    default_summary: str
    default_coursework_count: int = 10
    project_slots: int = 4
    max_skills_per_row: int = 10
    coursework: list[CourseworkItem] = Field(default_factory=list)
    projects: list[ProjectBankEntry] = Field(default_factory=list)
    skill_groups: list[SkillGroupEntry] = Field(default_factory=list)

    def project_map(self) -> dict[str, ProjectBankEntry]:
        return {entry.id: entry for entry in self.projects}

    def all_verified_skills(self) -> list[str]:
        seen: set[str] = set()
        skills: list[str] = []
        for group in self.skill_groups:
            for item in group.all_skills():
                key = item.lower()
                if key not in seen:
                    seen.add(key)
                    skills.append(item)
        for project in self.projects:
            for item in project.skills:
                cleaned = item.strip()
                key = cleaned.lower()
                if key and key not in seen:
                    seen.add(key)
                    skills.append(cleaned)
        return skills

    def default_projects(self) -> list[ProjectBankEntry]:
        flagged = [p for p in self.projects if p.in_base_cv]
        if len(flagged) >= self.project_slots:
            return flagged[: self.project_slots]
        chosen = list(flagged)
        chosen_ids = {p.id for p in chosen}
        for project in self.projects:
            if project.id not in chosen_ids:
                chosen.append(project)
                chosen_ids.add(project.id)
            if len(chosen) >= self.project_slots:
                break
        return chosen[: self.project_slots]

    def default_coursework(self) -> list[str]:
        return [item.name for item in self.coursework[: self.default_coursework_count]]

    def default_skill_rows(self) -> dict[str, list[str]]:
        return {
            group.key: list(group.core[: self.max_skills_per_row]) for group in self.skill_groups
        }

    def build_render_context(
        self,
        summary: str | None = None,
        coursework_names: list[str] | None = None,
        selected_projects: list[tuple[ProjectBankEntry, list[str]]] | None = None,
        skill_rows: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        resolved_summary = (summary or self.default_summary).strip()
        resolved_coursework = (
            coursework_names if coursework_names is not None else self.default_coursework()
        )
        coursework_line = ", ".join(resolved_coursework)
        if coursework_line and not coursework_line.endswith("."):
            coursework_line += "."

        resolved_projects = (
            selected_projects
            if selected_projects is not None
            else [(p, list(p.base_bullets)) for p in self.default_projects()]
        )
        rendered_projects = [
            {
                "header": entry.format_header(),
                "title": entry.title.strip(),
                "context": entry.context.strip(),
                "period": entry.period.strip(),
                "url": entry.url.strip(),
                "bullets": list(bullets),
            }
            for entry, bullets in resolved_projects
        ]

        resolved_skills = skill_rows if skill_rows is not None else self.default_skill_rows()
        rendered_skill_rows = []
        for group in self.skill_groups:
            items = resolved_skills.get(group.key, group.core)
            rendered_skill_rows.append(
                {
                    "key": group.key,
                    "label": group.label,
                    "skills_text": ", ".join(items[: self.max_skills_per_row]),
                }
            )

        context: dict[str, Any] = {
            "summary": resolved_summary,
            "coursework_line": coursework_line,
            "projects": rendered_projects,
            "skill_rows": rendered_skill_rows,
        }
        for idx, item in enumerate(rendered_projects, start=1):
            context[f"p{idx}"] = item
        return context


def load_resume_bank(path: Path) -> ResumeBank:
    if not path.exists():
        raise FileNotFoundError(
            f"Resume bank file not found at {path}. "
            "Copy config/resume_bank.example.yaml to config/resume_bank.yaml."
        )
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return ResumeBank.model_validate(data if isinstance(data, dict) else {})
