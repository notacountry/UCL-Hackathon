from typing import Any
import json
import uuid
from datetime import datetime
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

    def _safe_json_parse(self, text: str) -> Any:
        """Parse JSON from model output, handling cases where JSON is embedded in text.
        
        Similar to the approach used in orchestrator.py for robustness.
        """
        text = text.strip()
        try:
            return json.loads(text)
        except Exception:
            # Try to extract JSON from markdown code blocks or surrounding text
            import re
            # Look for JSON in code blocks
            code_block_match = re.search(r'```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```', text, re.DOTALL)
            if code_block_match:
                try:
                    return json.loads(code_block_match.group(1))
                except Exception:
                    pass
            # Look for standalone JSON object or array
            json_match = re.search(r'(\{.*\}|\[.*\])', text, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group(1))
                except Exception:
                    pass
        # If all parsing fails, return the raw text
        return {"raw_response": text, "parse_error": True}

    def run_structured(self, prompt: str) -> dict:
        """Run the agent with structured output.
        
        Calls the model with instructions to return ONLY valid JSON conforming to a 
        specific schema. This enables glass-box observability of the agent's reasoning.
        
        Expected output schema:
        {
          "plan": ["step 1...", "step 2...", ...],
          "tools_used": ["tool_a", "tool_b", ...],
          "assumptions": ["assumption 1", "assumption 2", ...],
          "uncertainty": 0.0-1.0,
          "final_answer": "short summary",
          "full_answer": "detailed explanation",
          "notes_for_explainer": "what seemed most important..."
        }
        
        Args:
            prompt: The task prompt for the agent.
            
        Returns:
            A dictionary with the structured output. If parsing fails, includes 
            "parse_error": True and "raw_response" fields.
        """
        self._load_env_if_present()
        
        llm = holistic_ai_bedrock.get_chat_model(self.model_name)
        
        # Build a structured prompt with JSON schema instructions
        schema_description = """
{
  "plan": ["step 1", "step 2", "..."],
  "tools_used": ["tool_a", "tool_b"],
  "assumptions": ["assumption 1", "assumption 2"],
  "uncertainty": 0.5,
  "final_answer": "concise answer",
  "full_answer": "detailed explanation",
  "notes_for_explainer": "key reasoning points"
}
"""
        
        structured_prompt = f"""You are a helpful assistant that provides structured, transparent reasoning.

For the following task, respond with ONLY valid JSON matching this exact schema:
{schema_description}

Instructions:
- "plan": List the steps you would take to solve this (as strings)
- "tools_used": List any tools/resources you'd use (e.g., "calculator", "web_search", "memory")
- "assumptions": List key assumptions you're making
- "uncertainty": Your confidence level (0.0 = very uncertain, 1.0 = very confident)
- "final_answer": A short, direct answer
- "full_answer": A detailed explanation of your reasoning
- "notes_for_explainer": Notes about what was most important in your decision-making

Respond with ONLY the JSON object, no additional text.

TASK:
{prompt}"""
        
        messages = [
            {"role": "system", "content": "You are a helpful assistant that returns structured JSON responses."},
            {"role": "user", "content": structured_prompt},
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
                response_text = content
            else:
                response_text = json.dumps(content)
        except Exception as e:
            raise RuntimeError(f"Failed to extract generation content: {e}")
        
        # Parse the JSON response
        parsed = self._safe_json_parse(response_text)
        
        # Ensure we have a dict with expected fields (provide defaults if needed)
        if not isinstance(parsed, dict):
            parsed = {"raw_response": str(parsed), "parse_error": True}
        
        # Add default fields if missing (to ensure consistent schema)
        defaults = {
            "plan": [],
            "tools_used": [],
            "assumptions": [],
            "uncertainty": 0.5,
            "final_answer": "",
            "full_answer": "",
            "notes_for_explainer": ""
        }
        for key, default_value in defaults.items():
            if key not in parsed:
                parsed[key] = default_value
        
        return parsed

    def run_with_trace(self, prompt: str) -> dict:
        """Run the agent and return both the structured output and a trace.
        
        This method provides full glass-box observability by capturing:
        - The exact prompt sent to the LLM
        - The raw response from the LLM
        - The parsed structured output
        - Metadata (run ID, model, timestamp)
        
        The trace format enables later analysis of where/why agent behavior diverged
        between baseline and variant prompts.
        
        Args:
            prompt: The task prompt for the agent.
            
        Returns:
            A dictionary with keys:
            - "trace": Trace metadata and execution steps
            - "output": The structured output from the agent
        """
        run_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat() + "Z"
        
        self._load_env_if_present()
        llm = holistic_ai_bedrock.get_chat_model(self.model_name)
        
        # Build structured prompt (same as run_structured)
        schema_description = """
{
  "plan": ["step 1", "step 2", "..."],
  "tools_used": ["tool_a", "tool_b"],
  "assumptions": ["assumption 1", "assumption 2"],
  "uncertainty": 0.5,
  "final_answer": "concise answer",
  "full_answer": "detailed explanation",
  "notes_for_explainer": "key reasoning points"
}
"""
        
        structured_prompt = f"""You are a helpful assistant that provides structured, transparent reasoning.

For the following task, respond with ONLY valid JSON matching this exact schema:
{schema_description}

Instructions:
- "plan": List the steps you would take to solve this (as strings)
- "tools_used": List any tools/resources you'd use (e.g., "calculator", "web_search", "memory")
- "assumptions": List key assumptions you're making
- "uncertainty": Your confidence level (0.0 = very uncertain, 1.0 = very confident)
- "final_answer": A short, direct answer
- "full_answer": A detailed explanation of your reasoning
- "notes_for_explainer": Notes about what was most important in your decision-making

Respond with ONLY the JSON object, no additional text.

TASK:
{prompt}"""
        
        messages = [
            {"role": "system", "content": "You are a helpful assistant that returns structured JSON responses."},
            {"role": "user", "content": structured_prompt},
        ]
        
        lc_messages = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            else:
                lc_messages.append(HumanMessage(content=content))
        
        # Call the model
        result = llm._generate(messages=lc_messages)
        try:
            content = result.generations[0].message.content
            if isinstance(content, str):
                response_raw = content
            else:
                response_raw = json.dumps(content)
        except Exception as e:
            raise RuntimeError(f"Failed to extract generation content: {e}")
        
        # Parse the structured output
        structured_output = self._safe_json_parse(response_raw)
        
        # Ensure we have a dict with expected fields
        if not isinstance(structured_output, dict):
            structured_output = {"raw_response": str(structured_output), "parse_error": True}
        
        defaults = {
            "plan": [],
            "tools_used": [],
            "assumptions": [],
            "uncertainty": 0.5,
            "final_answer": "",
            "full_answer": "",
            "notes_for_explainer": ""
        }
        for key, default_value in defaults.items():
            if key not in structured_output:
                structured_output[key] = default_value
        
        # Build the trace
        trace = {
            "run_id": run_id,
            "timestamp": timestamp,
            "model": self.model_name,
            "input_prompt": prompt,
            "steps": [
                {
                    "step_id": 0,
                    "type": "llm_call",
                    "role": "solver",
                    "prompt_sent": structured_prompt,
                    "response_raw": response_raw,
                }
            ],
            "output": structured_output,
        }
        
        return {
            "trace": trace,
            "output": structured_output,
        }

