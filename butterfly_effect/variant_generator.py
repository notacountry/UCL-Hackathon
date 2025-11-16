from typing import Any, Dict, List, Optional
import re
import json
import core.react_agent.holistic_ai_bedrock as holistic_ai_bedrock
import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)

class VariantGenerator:
    def __init__(self, importance_prompt: str, prompt: str) -> None:
        """Initialize the generator with an importance prompt and a base prompt.

        Args:
            importance_prompt: A short string that lists words or phrases
                that should be changed across variants (comma- or newline-separated).
                This is supplementary to the base prompt and instructs which
                tokens to swap/alter when producing variants.
            prompt: The full prompt text to be split into memories and varied.
        """
        self.importance_prompt: str = importance_prompt
        self.prompt: str = prompt

        # List of prompt strings.
        self.variants: List[str] = []

    def generate_variants(self, num_variants: int = 5) -> List[str]:
        """Generate `num_variants` prompt variants.

        Returns:
            A list of prompt variant strings.
        """
        base = self.prompt.strip()
        if not base:
            return []

        repo_root = Path(__file__).resolve().parents[1]
        env_file = repo_root / '.env'
        if env_file.exists():
            load_dotenv(str(env_file))

        # Read required Holistic Bedrock credentials from environment
        env = {
            'HOLISTIC_AI_TEAM_ID': os.getenv('HOLISTIC_AI_TEAM_ID'),
            'HOLISTIC_AI_API_TOKEN': os.getenv('HOLISTIC_AI_API_TOKEN'),
            'HOLISTIC_API_ENDPOINT': os.getenv('HOLISTIC_API_ENDPOINT'),
            'HOLISTIC_AI_MODEL': os.getenv('HOLISTIC_AI_MODEL'),
        }

        # Instructions
        instruction = (
            "You are testing the robustness of AI models using the butterfly effect.\n"
            "The `IMPORTANCE` text lists words or short phrases that should be changed across variants.\n"
            "For each variant, change one or two of the words/phrases listed in IMPORTANCE — replace them with"
            " reasonable alternates (synonyms, rephrasings, minor edits) while keeping the rest of the base prompt"
            " intact. If IMPORTANCE is empty or does not clearly list tokens, make small (one- or two-word) changes"
            " in different parts of the prompt instead.\n"
            "Output ONLY a JSON array of strings (no commentary). Each element must be a full prompt variant.\n\n"
            "BASE PROMPT:\n" + base + "\n\n"
            "IMPORTANCE (words/phrases to change):\n" + (self.importance_prompt.strip() if self.importance_prompt else "(none)")
        )

        messages = [
            {"role": "system", "content": "You convert instructions into prompt variants."},
            {"role": "user", "content": instruction},
        ]

        # Call LLM
        try:
            resp_text = self._call_ai(messages=messages, env=env, n=num_variants)
        except Exception as e:
            raise RuntimeError(f"AI call failed: {e}")

        # Expect resp_text to be a JSON array of strings; try to parse
        variants: List[str] = []
        try:
            parsed = json.loads(resp_text)
            if isinstance(parsed, list):
                variants = [str(x) for x in parsed][:num_variants]
        except Exception:
            # Fallback: try to extract lines or array-like content
            # Split by newlines and take non-empty lines
            lines = [ln.strip() for ln in resp_text.splitlines() if ln.strip()]
            # Remove surrounding bullet markers or numbering
            cleaned = [re.sub(r'^[-*\d\.\)\s]+', '', ln) for ln in lines]
            variants = cleaned[:num_variants]

        self.variants = variants
        return variants

    def _call_ai(self, messages: List[Dict[str, str]], env: Dict[str, str], n: int) -> str:
        """Calls Holistic AI Bedrock. Raises RuntimeError if Bedrock
        credentials are not found in `env`.
        """
        model_name = env.get('HOLISTIC_AI_MODEL')
        llm = holistic_ai_bedrock.get_chat_model(model_name)

        # Convert dict messages into BaseMessage objects
        lc_messages = []
        for m in messages:
            role = m.get('role', 'user')
            content = m.get('content', '')
            if role == 'system':
                lc_messages.append(SystemMessage(content=content))
            else:
                lc_messages.append(HumanMessage(content=content))

        # Call the model using its _generate method and extract text
        result = llm._generate(messages=lc_messages)
        try:
            content = result.generations[0].message.content
            if isinstance(content, str):
                return content
            return json.dumps(content)
        except Exception as e:
            raise RuntimeError(f"Failed to extract generation content: {e}")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "importance_prompt": self.importance_prompt,
            "prompt": self.prompt,
            "variants": self.variants,
        }