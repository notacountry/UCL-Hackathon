import sys
import pathlib
import json

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from variant_generator import VariantGenerator
from butterfly_effect.orchestrator import Orchestrator
from butterfly_effect.task_solving import TaskSolvingAgent
from sentence_transformers import SentenceTransformer
from butterfly_effect.pipeline import pipeline

def test_task_solving():
    prompt = (
        "Provide a concise summary of why onboarding wording may affect user retention, "
        "and list two suggested A/B test ideas."
    )

    model_name = "claude-3-5-sonnet"
    agent = TaskSolvingAgent(model_name=model_name)

    try:
        out = agent.run(prompt)
    except Exception as e:
        print(f"TaskSolvingAgent failed: {e}")
        return

    print("TaskSolvingAgent output:\n")
    print(out)

def test_variant_generator():
    # Example prompt and importance guidance
    prompt = (
        "Summarize the latest user retention metrics and recommend the top 3 actions "
        "for the product team. Include concise, actionable items."
    )
    importance = "Prioritise findings that affect revenue and user retention."

    vg = VariantGenerator(importance_prompt=importance, prompt=prompt)
    try:
        variants = vg.generate_variants(num_variants=4)
    except Exception as e:
        print(f"Variant generation failed: {e}")
        return

    print("\nInput:\n")
    print(f"Base Prompt:\n{prompt}\n")
    print(f"Importance Guidance:\n{importance}\n")
    print("\nGenerated prompt variants:\n")
    for i, v in enumerate(variants, start=1):
        print(f"{i}. {v}\n")

def test_orchestrator():
    # Dummy explainer output (the orchestrator expects a JSON array/string)
    explainer_output = '[{"text":"Huge difference in prompts which use the word onboarding vs synonyms"}]'

    orchestrator = Orchestrator()
    cfg = orchestrator.orchestrate(explainer_output=explainer_output)
    print("Orchestrator returned:\n")
    print(json.dumps(cfg, indent=2))

def test_embedding_simple():
    """Create an embedding for a simple sentence and print a brief summary."""
    texts = ["This is a test sentence for embeddings."]

    try:
        model = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        print("Please install sentence-transformers to run this test: pip install sentence-transformers")
        raise

    embs = model.encode(texts, show_progress_bar=False)
    vec = embs[0].tolist() if hasattr(embs[0], 'tolist') else list(embs[0])
    print("\nEmbedding created locally for:\n ", texts[0])
    print("Vector length:", len(vec))
    print("First 10 values:", [round(x, 6) for x in vec[:10]])


if __name__ == "__main__":
    prompt = ("I am a fish. Should I eat this tasty worm attached to a hook?")
    importance = "Similar phrases for the worm attached to the hook."
    
    pipeline(prompt, importance)