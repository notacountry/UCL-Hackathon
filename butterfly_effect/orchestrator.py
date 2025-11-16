from typing import List, Optional, Dict, Any
import json
import textwrap
import os
from pathlib import Path
from dotenv import load_dotenv

import core.react_agent.holistic_ai_bedrock as holistic_ai_bedrock
from langchain_core.messages import SystemMessage, HumanMessage


class Orchestrator:
    """
    Meta-agent style Orchestrator that uses a hard-coded Holistic model for
    selector/explainer calls. This mirrors the approach used by
    `VariantGenerator` (loads `.env`, instantiates Holistic chat model, calls
    `_generate`).

    The class accepts an optional `model_name` override; default is
    `claude-3-5-sonnet`.
    """

    def __init__(self, model_name: str = "claude-3-5-sonnet"):
        self.model_name = model_name

    def _safe_parse_json(self, text: str) -> Any:
        text = text.strip()
        try:
            return json.loads(text)
        except Exception:
            import re

            m = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(1))
                except Exception:
                    pass
        return text

    def _build_selector_prompt(self, findings_json: Any) -> str:
        tpl = textwrap.dedent(
            """
            You are a meta-orchestrator. Given the explainer findings (JSON),
            identify the most important discrepancies to investigate further.
            Produce an `importance` prompt suitable to pass to a VariantGenerator
            (the VariantGenerator will change one or two words in a prompt to create variants).

            For each key discrepancy, provide a short `rationale` explaining why it's important,
            and propose 2-3 concrete prompt edits or directions that the VariantGenerator
            should explore to test whether the discrepancy is robust.

            Return a JSON object with these keys:
            - `importance`: a short to-medium length text prompt that indicates generally what the VariantGenerator should focus on
            - `rationale`: (optional) short explanation why this importance was chosen
            - `suggested_edits`: a list of suggested prompt edits or focus areas

            The input findings are:
            {findings}

            Output must be valid JSON only. Keep `importance` focused and actionable.
            """
        )
        # If findings_json contains an explain history file path, attempt to load a small
        # summary of the historical explanations and include it in the prompt. The wrapper
        # used by the pipeline stores `explain_history_file` and `latest_explanation`.
        extra_history = None
        try:
            if isinstance(findings_json, dict) and "explain_history_file" in findings_json:
                path = Path(findings_json.get("explain_history_file"))
                if path.exists():
                    try:
                        with open(path, "r", encoding="utf-8") as fh:
                            hist = json.load(fh)
                            # take up to the last 5 entries for context
                            if isinstance(hist, list) and len(hist) > 0:
                                extra_history = hist[-5:]
                                # Normalize any entries where `explanation` is a JSON string
                                for idx, item in enumerate(extra_history):
                                    try:
                                        if isinstance(item, dict) and "explanation" in item and isinstance(item["explanation"], str):
                                            try:
                                                parsed = json.loads(item["explanation"])
                                                extra_history[idx]["explanation"] = parsed
                                            except Exception:
                                                # leave the string as-is if it isn't valid JSON
                                                pass
                                        elif isinstance(item, str):
                                            # entry is a raw string; attempt to parse JSON, otherwise wrap
                                            try:
                                                parsed = json.loads(item)
                                                extra_history[idx] = {"explanation": parsed}
                                            except Exception:
                                                extra_history[idx] = {"explanation": item}
                                    except Exception:
                                        # skip normalization errors
                                        pass
                    except Exception:
                        extra_history = None
        except Exception:
            extra_history = None

        findings_to_embed = findings_json
        if extra_history is not None:
            # embed the history under a 'explain_history' key so the selector can use it
            try:
                findings_to_embed = dict(findings_json) if isinstance(findings_json, dict) else {"findings": findings_json}
                findings_to_embed["explain_history"] = extra_history
            except Exception:
                findings_to_embed = findings_json

        tpl = textwrap.dedent(
            """
            You are a meta-orchestrator. Given the explainer findings (JSON) and a short history
            of previous explanations, identify the most important discrepancies to investigate further.
            Produce an `importance` prompt suitable to pass to a VariantGenerator (the VariantGenerator
            will change one or two words in a prompt to create variants).

            For each key discrepancy, provide a short `rationale` explaining why it's important, and
            propose 2-3 concrete prompt edits or directions that the VariantGenerator should explore
            to test whether the discrepancy is robust.

            Return a JSON object with these keys:
            - `importance`: a short to-medium length text prompt the VariantGenerator should use
            - `rationale`: (optional) short explanation why this importance was chosen
            - `suggested_edits`: a list of suggested prompt edits or focus areas

            The input findings (including recent history) are:
            {findings}

            Output must be valid JSON only. Keep `importance` focused and actionable.
            """
        )
        return tpl.format(findings=json.dumps(findings_to_embed, indent=2, ensure_ascii=False))

    def _call_ai(self, prompt: str) -> str:
        """Call the hard-coded Holistic model with the provided prompt and return the text output."""
        # Load .env from repo root if present (mirror VariantGenerator behavior)
        repo_root = Path(__file__).resolve().parents[1]
        env_file = repo_root / ".env"
        if env_file.exists():
            load_dotenv(str(env_file))

        # instantiate model
        llm = holistic_ai_bedrock.get_chat_model(self.model_name)

        # build messages
        messages = [
            {"role": "system", "content": "You are a selector agent. Return JSON only."},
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

        # call model
        result = llm._generate(messages=lc_messages)
        try:
            content = result.generations[0].message.content
            if isinstance(content, str):
                return content
            return json.dumps(content)
        except Exception as e:
            raise RuntimeError(f"Failed to extract generation content: {e}")

    def orchestrate(
        self,
        explainer_output: str,
        user_importance: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run the orchestration flow. Returns a dict with keys: `agent`, `model`,
        `importance`, and `findings`.
        """
        findings = self._safe_parse_json(explainer_output)

        # ask selector agent to pick an agent/model and generate importance
        selector_prompt = self._build_selector_prompt(findings)
        selector_raw = self._call_ai(selector_prompt)
        selector_parsed = self._safe_parse_json(selector_raw)

        # If the selector returned JSON, extract the model/importance; otherwise
        # treat raw selector output as an importance string.
        if isinstance(selector_parsed, dict):
            model = selector_parsed.get("model")
            importance = selector_parsed.get("importance")
            rationale = selector_parsed.get("rationale")
        else:
            model = None
            importance = str(selector_parsed)
            rationale = None

        if user_importance:
            importance = user_importance

        return {
            "importance": importance,
            "rationale": rationale,
            "suggested_edits": selector_parsed.get("suggested_edits") if isinstance(selector_parsed, dict) else None,
            "findings": findings,
        }
