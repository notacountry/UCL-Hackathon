from typing import Any
import json
from pathlib import Path
from dotenv import load_dotenv

import core.react_agent.holistic_ai_bedrock as holistic_ai_bedrock
from langchain_core.messages import SystemMessage, HumanMessage


class TaskSolvingAgent:
    """
    Minimal TaskSolvingAgent: given a prompt and a Holistic model name,
    returns the model's text output. This intentionally mirrors the simple
    LLM-call pattern used in `VariantGenerator`.

    Usage:
      agent = TaskSolvingAgent(model_name="claude-3-5-sonnet")
      output = agent.run("Summarize user metrics...")
    """

    def __init__(self, model_name: str):
        self.model_name = model_name

    def _load_env_if_present(self) -> None:
        """Load repository .env if present (non-invasive)."""
        repo_root = Path(__file__).resolve().parents[1]
        env_file = repo_root / ".env"
        if env_file.exists():
            load_dotenv(str(env_file))

    def _call_model(self, prompt: str) -> str:
        """Instantiate the Holistic chat model and call it with `prompt`.

        Returns the raw text content from the first generation.
        """
        self._load_env_if_present()

        llm = holistic_ai_bedrock.get_chat_model(self.model_name)

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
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

    def run(self, prompt: str) -> str:
        """Run the agent on `prompt` and return the model text output."""
        return self._call_model(prompt)
