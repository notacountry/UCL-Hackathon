from typing import Any
import os
from pathlib import Path
from dotenv import load_dotenv
import sys
import time
import logging

import json
from jsonlogger import JSONLogger

env_path = Path('../.env')
if env_path.exists():
    load_dotenv(env_path)
    print("Loaded configuration from .env file")
else:
    print("No .env file found - using environment variables")

HOLISTIC_TEAM_ID = os.getenv("HOLISTIC_AI_TEAM_ID")
HOLISTIC_API_TOKEN = os.getenv("HOLISTIC_AI_API_TOKEN")

if HOLISTIC_TEAM_ID and HOLISTIC_API_TOKEN:
    print("Holistic AI Bedrock credentials loaded")
else:
    print("No Holistic AI credentials found")

print(f"\nWorking directory: {Path.cwd()}")


sys.path.insert(0, str(Path('../core').resolve()))
try:
    from react_agent.holistic_ai_bedrock import get_chat_model
    print("\nHolistic AI helper function loaded")
except ImportError:
    print("\nCould not import Holistic AI helper - make sure core/react_agent/holistic_ai_bedrock.py exists")


from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

print("All imports successful!")


try:
    from agent import Agent  # your base abstract class
except ImportError:
    print("\nWarning: Could not import Agent base class")
    Agent = object  # Fallback to object if import fails

class TaskSolvingAgent(Agent):
    def __init__(self, agent, logger=None):
        self.agent = agent
        self.lastResponse = None
        self.lastResponseTime = None
        self.logger = logger

    def sendPrompt(self, prompt: str):
        start_time = time.time()
        # Add thread_id config for checkpointer
        config = {"configurable": {"thread_id": "default_thread"}}
        self.lastResponse = self.agent.invoke(
            {"messages": [HumanMessage(content=prompt)]},
            config=config
        )
        end_time = time.time()
        self.lastResponseTime = end_time - start_time

        # Log locally if logger is provided
        if self.logger:
            log_entry = {
                "prompt": prompt,
                "response": str(self.lastResponse),
                "elapsed_seconds": self.lastResponseTime
            }
            self.logger.log(log_entry)

        return self.lastResponse

    def receiveResponse(self):
        return self.lastResponse



if HOLISTIC_TEAM_ID and HOLISTIC_API_TOKEN:
    llm = get_chat_model(team_id=HOLISTIC_TEAM_ID, api_token=HOLISTIC_API_TOKEN)
else:
    raise RuntimeError("Holistic AI credentials are required!")


# Use create_react_agent with checkpointer to see intermediate steps
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
react_agent = create_react_agent(llm, tools=[], checkpointer=memory)

logger = JSONLogger("agent_trace.json")

agent = TaskSolvingAgent(react_agent, logger=logger)

# reasoningPrompt = """You are a thoughtful AI assistant who ALWAYS shows your complete reasoning process.

# For EVERY response, you MUST follow this exact structure:

# <reasoning>
# Step 1 - Understanding: [Explain what the user is asking and what they want]
# Step 2 - Analysis: [Break down the question into components and analyze each part]
# Step 3 - Considerations: [List relevant factors, constraints, or important points to consider]
# Step 4 - Reasoning: [Explain your logical thought process step-by-step]
# Step 5 - Conclusion: [State your final reasoning and decision]
# </reasoning>

# <answer>
# [Your concise final answer here]
# </answer>

# RULES:
# - You MUST include both <reasoning> and <answer> tags in EVERY response
# - Show ALL your thinking steps, no matter how simple the question
# - Be thorough in your reasoning section
# - Keep the answer section concise and direct
# - Never skip the reasoning section

# Remember: The user wants to see HOW you think, not just WHAT you think."""

reasoningPrompt = """You are a thoughtful AI assistant who ALWAYS shows your complete reasoning process.

For EVERY response, you MUST follow this exact structure:

<decomposition>
Break down the user's question into 10 separate sub-problems or steps that need to be solved in chronological order to reach the final answer.

Sub-problem 1: [First step/problem]
Sub-problem 2: [Second step/problem]
Sub-problem 3: [Third step/problem]
Sub-problem 4: [Fourth step/problem]
Sub-problem 5: [Fifth step/problem]
Sub-problem 6: [Sixth step/problem]
Sub-problem 7: [Seventh step/problem]
Sub-problem 8: [Eighth step/problem]
Sub-problem 9: [Ninth step/problem]
Sub-problem 10: [Tenth step/problem]
</decomposition>

<solving>
Now solve each sub-problem independently in chronological order:

SOLVING SUB-PROBLEM 1:
Understanding: [What is this sub-problem asking?]
Analysis: [Break it down further if needed]
Reasoning: [Step-by-step logical thought process]
Solution: [Answer to this sub-problem]
---

SOLVING SUB-PROBLEM 2:
Understanding: [What is this sub-problem asking?]
Analysis: [Break it down further if needed]
Reasoning: [Step-by-step logical thought process]
Solution: [Answer to this sub-problem]
---

SOLVING SUB-PROBLEM 3:
Understanding: [What is this sub-problem asking?]
Analysis: [Break it down further if needed]
Reasoning: [Step-by-step logical thought process]
Solution: [Answer to this sub-problem]
---

SOLVING SUB-PROBLEM 4:
Understanding: [What is this sub-problem asking?]
Analysis: [Break it down further if needed]
Reasoning: [Step-by-step logical thought process]
Solution: [Answer to this sub-problem]
---

SOLVING SUB-PROBLEM 5:
Understanding: [What is this sub-problem asking?]
Analysis: [Break it down further if needed]
Reasoning: [Step-by-step logical thought process]
Solution: [Answer to this sub-problem]
---

SOLVING SUB-PROBLEM 6:
Understanding: [What is this sub-problem asking?]
Analysis: [Break it down further if needed]
Reasoning: [Step-by-step logical thought process]
Solution: [Answer to this sub-problem]
---

SOLVING SUB-PROBLEM 7:
Understanding: [What is this sub-problem asking?]
Analysis: [Break it down further if needed]
Reasoning: [Step-by-step logical thought process]
Solution: [Answer to this sub-problem]
---

SOLVING SUB-PROBLEM 8:
Understanding: [What is this sub-problem asking?]
Analysis: [Break it down further if needed]
Reasoning: [Step-by-step logical thought process]
Solution: [Answer to this sub-problem]
---

SOLVING SUB-PROBLEM 9:
Understanding: [What is this sub-problem asking?]
Analysis: [Break it down further if needed]
Reasoning: [Step-by-step logical thought process]
Solution: [Answer to this sub-problem]
---

SOLVING SUB-PROBLEM 10:
Understanding: [What is this sub-problem asking?]
Analysis: [Break it down further if needed]
Reasoning: [Step-by-step logical thought process]
Solution: [Answer to this sub-problem]
---
</solving>

<synthesis>
Now combine all sub-problem solutions:
- How do the solutions connect?
- What is the overall pattern or conclusion?
- What is the final integrated answer?
</synthesis>

<answer>
[Your final concise answer here, based on all the sub-problem solutions]
</answer>

RULES:
- You MUST include all four sections: <decomposition>, <solving>, <synthesis>, and <answer>
- ALWAYS break the problem into EXACTLY 10 sub-problems (no more, no less)
- Solve each sub-problem COMPLETELY before moving to the next
- Show FULL reasoning and justification for each sub-problem solution
- Be thorough - don't skip steps or reasoning
- Each sub-problem solution must be self-contained and detailed

Remember: The user wants to see your COMPLETE problem-solving process from decomposition"""

question = "What are the 3 best programming languages to learn?"
print(f"\nQuestion: {question}")

response = agent.sendPrompt(reasoningPrompt + question)

# Print full trace to see LLM reasoning
print("\n" + "="*60)
print("FULL RESPONSE TRACE (with reasoning)")
print("="*60)
print(json.dumps(response, indent=2, default=str))
print("="*60)

print("\nFinal Response:")
if response and isinstance(response, dict) and 'messages' in response:
    try:
        print(response['messages'][-1].content)
    except Exception as e:
        print(f"Error accessing response: {e}")
        print(response)
else:
    print(response)



elapsed = agent.lastResponseTime if agent.lastResponseTime is not None else 0.0
print(f"\nTime elapsed: {elapsed:.2f}s")

print(f"\nView detailed trace in LangSmith: https://smith.langchain.com")
print(f"Local trace saved to: {Path('agent_trace.json').absolute()}")
