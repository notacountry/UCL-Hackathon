from typing import Any, Dict, List, Optional
import re
import json
import requests
import env_handler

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
            importance_prompt: A prompt highlighting which parts of the base
                prompt are important (used to guide variant generation).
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
        # Use an LLM to generate variants. Prefer OpenAI when an API key is
        # available; otherwise attempt Holistic AI Bedrock using .env creds.
        base = self.prompt.strip()
        if not base:
            return []

        env = env_handler._load_env()

        # Build an instruction for the model
        instruction = (
            "You are a prompt-authoring assistant. Given the base prompt and an "
            "importance prompt that highlights which parts are important, produce"
            f" {num_variants} distinct, high-quality variants of the base prompt."
            " Output only a JSON array of strings (no extra commentary). Each array"
            " element should be a full prompt variant suitable for feeding to an LLM.\n\n"
            "BASE PROMPT:\n" + base + "\n\n"
            "IMPORTANCE:\n" + (self.importance_prompt.strip() if self.importance_prompt else "None")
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
        import json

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
        """Call an available LLM provider and return the raw text response.

        Prefers OpenAI when `OPENAI_API_KEY` is present in `env`. Otherwise
        attempts Holistic AI Bedrock when `HOLISTIC_AI_API_TOKEN` and
        `HOLISTIC_AI_TEAM_ID` are present. Raises RuntimeError if no creds.
        """
        # 1) OpenAI
        openai_key = env.get('OPENAI_API_KEY') or env.get('OPENAI_KEY')
        if openai_key:
            model = env.get('OPENAI_MODEL', 'gpt-4')
            url = 'https://api.openai.com/v1/chat/completions'
            payload = {
                'model': model,
                'messages': messages,
                'n': 1,
                'max_tokens': 1024,
            }
            headers = {
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {openai_key}',
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            # Expecting Chat Completions format
            try:
                return data['choices'][0]['message']['content']
            except Exception:
                return json.dumps(data)

        # 2) Holistic AI Bedrock fallback
        team_id = env.get('HOLISTIC_AI_TEAM_ID')
        api_token = env.get('HOLISTIC_AI_API_TOKEN')
        if team_id and api_token:
            endpoint = env.get(
                'HOLISTIC_API_ENDPOINT',
                'https://ctwa92wg1b.execute-api.us-east-1.amazonaws.com/prod/invoke',
            )
            payload = {
                'team_id': team_id,
                'api_token': api_token,
                'model': env.get('HOLISTIC_AI_MODEL', 'us.anthropic.claude-3-5-sonnet-20241022-v2:0'),
                'messages': messages,
                'max_tokens': 1024,
            }
            headers = {
                'Content-Type': 'application/json',
                'X-Team-ID': team_id,
                'X-API-Token': api_token,
            }
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            # Try to extract text similarly to HolisticAIBedrock._generate
            if isinstance(data, dict):
                if 'content' in data and len(data['content']) > 0:
                    first = data['content'][0]
                    if isinstance(first, dict):
                        return first.get('text', json.dumps(first))
                    return str(first)
                if 'text' in data:
                    return data['text']
            return json.dumps(data)

        raise RuntimeError('No supported LLM API key found in environment (.env)')

    def as_dict(self) -> Dict[str, Any]:
        return {
            "importance_prompt": self.importance_prompt,
            "prompt": self.prompt,
            "variants": self.variants,
        }