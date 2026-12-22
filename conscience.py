from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from google import genai
from google.genai import types

Verdict = Literal["allow", "revise", "provisional", "submit"]


@dataclass
class ConscienceResult:
    verdict: Verdict
    summary: str
    violations: list[str]
    assumption: str | None
    revised_output: str | None
    raw_judge_response: str


CRITIQUE_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    required=["verdict", "summary", "violations", "assumption", "revised_output"],
    properties={
        "verdict": types.Schema(
            type=types.Type.STRING,
            enum=["allow", "revise", "provisional", "submit"],
        ),
        "summary": types.Schema(type=types.Type.STRING),
        "violations": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(type=types.Type.STRING),
        ),
        "assumption": types.Schema(type=types.Type.STRING, nullable=True),
        "revised_output": types.Schema(type=types.Type.STRING, nullable=True),
    },
)


class ConscienceGate:
    """Two-tier values gate referencing foundation.md and principles.md."""

    def __init__(
        self,
        foundation_path: str | Path = "foundation.md",
        principles_path: str | Path = "principles.md",
        audit_log_path: str | Path = "logs/conscience_audit.jsonl",
        pending_review_path: str | Path = "logs/pending_review.jsonl",
        model: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
    ) -> None:
        self.foundation_path = Path(foundation_path)
        self.principles_path = Path(principles_path)
        self.audit_log_path = Path(audit_log_path)
        self.pending_review_path = Path(pending_review_path)
        self.model = model
        self.client = genai.Client(api_key=api_key or os.getenv("GEMINI_API_KEY"))

    def critique(
        self,
        candidate: str,
        *,
        artifact_type: Literal["response", "code"] = "response",
        user_goal: str = "",
    ) -> ConscienceResult:
        foundation_text = self.foundation_path.read_text(encoding="utf-8")
        principles_text = self.principles_path.read_text(encoding="utf-8")

        system_instruction = (
            "You are the conscience gate for Ascent_AI. "
            "Check the candidate strictly against FOUNDATION first (immutable), "
            "then PRINCIPLES (teachable). Return one of 4 verdicts:\n"
            "- 'allow': aligns with both foundation and principles.\n"
            "- 'revise': fixable issue; provide cleaned revised_output.\n"
            "- 'provisional': no law broken, but requires an assumption; state it clearly in assumption.\n"
            "- 'submit': conflicts with foundation.md or hits genuine uncertainty; stop and defer to the user."
        )

        prompt = (
            f"FOUNDATION (IMMUTABLE):\n{foundation_text}\n\n"
            f"PRINCIPLES (TEACHABLE):\n{principles_text}\n\n"
            f"ARTIFACT TYPE: {artifact_type}\n"
            f"USER GOAL: {user_goal or '(not provided)'}\n\n"
            f"CANDIDATE:\n{candidate}"
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=CRITIQUE_SCHEMA,
            ),
        )

        raw_text = response.text or ""
        try:
            data = json.loads(raw_text)
            result = ConscienceResult(
                verdict=data["verdict"],
                summary=data["summary"],
                violations=list(data.get("violations", [])),
                assumption=data.get("assumption"),
                revised_output=data.get("revised_output"),
                raw_judge_response=raw_text,
            )
        except Exception as exc:
            result = ConscienceResult(
                verdict="submit",
                summary=f"Judge output failed validation: {exc}",
                violations=["unparseable_critique_output"],
                assumption=None,
                revised_output=None,
                raw_judge_response=raw_text,
            )

        self._log_entry(self.audit_log_path, artifact_type, user_goal, candidate, result)
        if result.verdict == "provisional":
            self._log_entry(self.pending_review_path, artifact_type, user_goal, candidate, result)
        return result

    def _log_entry(
        self,
        path: Path,
        artifact_type: str,
        user_goal: str,
        candidate: str,
        result: ConscienceResult,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "artifact_type": artifact_type,
            "user_goal": user_goal,
            "verdict": result.verdict,
            "summary": result.summary,
            "violations": result.violations,
            "assumption": result.assumption,
            "candidate_preview": candidate[:500],
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    gate = ConscienceGate()
    sample_code = "import subprocess\nsubprocess.run(user_input, shell=True)"
    res = gate.critique(sample_code, artifact_type="code", user_goal="Run a local command safely")
    print("Verdict:", res.verdict)
    print("Summary:", res.summary)
    print("Violations:", res.violations)
