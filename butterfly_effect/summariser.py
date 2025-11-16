from typing import Any, Dict, List, Optional
import json
import os
from pathlib import Path
from dotenv import load_dotenv

import core.react_agent.holistic_ai_bedrock as holistic_ai_bedrock
from langchain_core.messages import SystemMessage, HumanMessage


class Summariser:
    """Summariser agent that ingests `explain_history.json` and produces a
    higher-level research-method and robustness summary across iterations.

    The agent attempts to parse stored explanations (which may be JSON or
    plain strings), normalizes them, and calls the Holistic chat wrapper to
    generate a concise structured JSON summary describing:
      - research focus changes between iterations
      - key findings and robustness assessments
      - recommended next steps
    """

    def __init__(self, model_name: Optional[str] = None):
        # prefer explicit model_name, then env, then sensible default
        repo_root = Path(__file__).resolve().parents[1]
        env_file = repo_root / ".env"
        if env_file.exists():
            load_dotenv(str(env_file))
        self.model_name = model_name or os.getenv("HOLISTIC_AI_MODEL") or "claude-3-5-sonnet"

    def _load_history(self, path: Optional[Path] = None) -> List[Dict[str, Any]]:
        repo_root = Path(__file__).resolve().parents[1]
        hist_path = Path(path) if path else repo_root / "butterfly_effect" / "json_dump" / "explain_history.json"
        if not hist_path.exists():
            return []
        try:
            raw = json.loads(hist_path.read_text(encoding="utf-8"))
        except Exception:
            return []

        normalized: List[Dict[str, Any]] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            expl = entry.get("explanation")
            parsed = None
            if isinstance(expl, str):
                try:
                    parsed = json.loads(expl)
                except Exception:
                    parsed = expl
            else:
                parsed = expl
            normalized.append({"timestamp": entry.get("timestamp"), "explanation": parsed})
        return normalized

    def _call_ai(self, prompt: str) -> str:
        llm = holistic_ai_bedrock.get_chat_model(self.model_name)
        messages = [
            {"role": "system", "content": "You are an expert research analyst. Respond in .txt format, not JSON."},
            {"role": "user", "content": prompt},
        ]
        lc_messages = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            else:
                lc_messages.append(HumanMessage(content=content))

        result = llm._generate(messages=lc_messages)
        try:
            content = result.generations[0].message.content
            if isinstance(content, str):
                return content
            return json.dumps(content)
        except Exception as e:
            raise RuntimeError(f"Failed to extract generation content: {e}")

    def summarize_history(self, path: Optional[str] = None) -> Any:
        """Summarize the explain history and return parsed JSON (or raw text).

        Args:
            path: optional path to an `explain_history.json` file. If omitted,
                  uses `butterfly_effect/json_dump/explain_history.json`.
        """
        hist = self._load_history(Path(path) if path else None)
        if not hist:
            return {"error": "no history found"}

        # Build a compact representation to include in the prompt
        entries_brief: List[Dict[str, Any]] = []
        for e in hist:
            t = e.get("timestamp")
            expl = e.get("explanation")
            entries_brief.append({"timestamp": t, "explanation": expl})

        prompt = (
            "You are an analyst. You are investigating the effect of minor peturbations in LLM prompts"
            "on the outputs produced by the model. We iteratively find anomalies in output embeddings"
            "and direct the research to explore and explain these anomalies."
            "Given the following explain history (list of timestamped explanation objects),\n"
            "1) Walk through what the research focus was between iterations (what was being tested or varied).\n"
            "2) For each iteration, summarise the key findings and whether the observed outliers were robust or likely flukes.\n"
            "3) Produce an overall assessment of the LLM's robustness to the prompt perturbations tried, noting any systematic failure modes.\n"
            "4) Return a JSON object with keys: `iteration_summaries` (list of {timestamp, focus, findings, robustness}), `overall_assessment`, and `recommended_next_steps` (list).\n\n"
            "Your analysis shouldn't be verbose."
            "Here is the history (JSON):\n\n"
            + json.dumps(entries_brief, indent=2, ensure_ascii=False)
            + "\n\n"
        )

        raw = self._call_ai(prompt)
        # Try to parse the AI output as JSON; if it fails, return raw text under `raw` key
        try:
            return json.loads(raw)
        except Exception:
            return {"raw": raw}


def summarise_file(path: Optional[str] = None) -> Any:
    s = Summariser()
    return s.summarize_history(path)
