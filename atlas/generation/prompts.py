"""Versioned prompt templates (prompts/*.yaml) + rendering."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import yaml

from ..config import WorkspaceConfig, settings
from ..text_utils import truncate

STRICT_ADDENDUM = (
    "\n\nIMPORTANT: Your previous answer was not fully supported by the passages. Use only facts that are "
    "stated in the passages, copy numbers exactly, and cite every sentence like [1]. If the passages do not "
    "contain the answer, reply exactly: \"I couldn't find this in the available documents.\""
)


def format_context(chunks) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        loc = f"source: {c.source}"
        if c.page:
            loc += f", page {c.page}"
        if c.section:
            loc += f", section: {c.section}"
        parts.append(f"[{i}] ({loc})\n{c.text}")
    return "\n\n".join(parts)


def format_history(history: List[dict], max_turns: int = 2) -> str:
    if not history:
        return "(none)"
    lines = []
    for m in history[-max_turns * 2 :]:
        who = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{who}: {truncate(m['content'], 250)}")
    return "\n".join(lines)


class PromptManager:
    def __init__(self, directory: Optional[Path] = None):
        self._dir = directory

    @property
    def dir(self) -> Path:
        return self._dir or settings.prompts_dir

    def _path(self, version: str) -> Path:
        return self.dir / f"{version}.yaml"

    def list_versions(self) -> List[dict]:
        out = []
        for p in sorted(self.dir.glob("*.yaml")):
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            out.append({"version": p.stem, "description": data.get("description", ""), "name": data.get("name", p.stem)})
        return out

    def load(self, version: str) -> dict:
        p = self._path(version)
        if not p.exists():
            known = ", ".join(v["version"] for v in self.list_versions())
            raise KeyError(f"Unknown prompt version '{version}'. Available: {known}")
        return yaml.safe_load(p.read_text(encoding="utf-8"))

    def save(self, version: str, data: dict) -> Path:
        p = self._path(version)
        p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8")
        return p

    def render(
        self, version: str, cfg: WorkspaceConfig, question: str, chunks, history: Optional[List[dict]] = None,
        strict: bool = False,
    ) -> List[dict]:
        tpl = self.load(version)
        extra = "\n".join(f"- {r}" for r in cfg.extra_rules)
        vars_ = {
            "assistant_name": cfg.assistant_name,
            "workspace_name": cfg.name,
            "workspace_description": cfg.description,
            "tone": cfg.tone,
            "extra_rules": extra,
            "context": format_context(chunks),
            "history": format_history(history or []),
            "question": question,
        }
        system = tpl["system"].format_map(_Safe(vars_)).strip()
        user = tpl["user"].format_map(_Safe(vars_)).strip()
        if strict:
            user += STRICT_ADDENDUM
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class _Safe(dict):
    def __missing__(self, key):  # unknown {placeholders} stay visible rather than crashing
        return "{" + key + "}"


prompt_manager = PromptManager()
