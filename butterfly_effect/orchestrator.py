from typing import List, Optional, Dict, Any
import json
import textwrap
import os
from pathlib import Path
from dotenv import load_dotenv

from butterfly_effect import ai_providers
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
        # include the allowed Holistic model names so the selector can only
        # choose from them; format the allowed list as a comma-separated string
        allowed = ai_providers.get_models("holistic_bedrock")
        allowed_str = ", ".join(allowed) if allowed else "(no models available)"

        tpl = textwrap.dedent(
            """
            You are a meta-orchestrator. Given the explainer findings (JSON),
            identify interesting discrepancies in the data and explore them further.
            They can be explored further by choosing a suitable model and
            by generating an `importance` prompt suitable to pass to a VariantGenerator.
            The VariantGenerator changes one or two words in a prompt to create variants.
            The importance prompt should direct the VariantGenerator's focus on which
            words to vary to best explore the discrepancies.

            IMPORTANT: You MUST choose a model NAME from the Holistic provider list below.
            The `model` field in your JSON MUST be exactly the model name (for example,
            `claude-3-opus`) and the value MUST be one of the following:
            {allowed_models}

            Return a JSON object with these keys:
            - `model`: the chosen Holistic model name (e.g. "claude-3-opus")
            - `importance`: a short to-medium length text prompt the VariantGenerator should use
            - `rationale`: (optional) short explanation why this model/importance were chosen

            The input findings are:
            {findings}

            Output must be valid JSON only. Keep `importance` focused and actionable.
            """
        )
        return tpl.format(findings=json.dumps(findings_json, indent=2), allowed_models=allowed_str)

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

        # Enforce: orchestrator may only select models from the Holistic list.
        try:
            holistic_models = ai_providers.get_models("holistic_bedrock")
        except Exception:
            holistic_models = []

        def _extract_name(m):
            # If caller returned provider:model, strip provider; otherwise return as-is
            if not m:
                return None
            if isinstance(m, str) and ":" in m:
                return m.split(":", 1)[1]
            return str(m)

        name = _extract_name(model)
        if not name or (name not in holistic_models):
            # pick hard-coded default holistic model name
            name = "claude-3-5-sonnet"
            note = "(model replaced with default Holistic model name: claude-3-5-sonnet)"
            rationale = (rationale + " " + note) if rationale else note
        # final model value is just the model name (no provider prefix)
        model = name

        if user_importance:
            importance = user_importance

        # Ensure sensible defaults: model defaults to hard-coded Holistic name
        if not model:
            model = "claude-3-5-sonnet"
            note = "(no model selected; using default Holistic model name: claude-3-5-sonnet)"
            rationale = (rationale + " " + note) if rationale else note
        return {
            "model": model,
            "importance": importance,
            "rationale": rationale,
            "findings": findings,
        }
