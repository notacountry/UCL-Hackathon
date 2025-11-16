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
from butterfly_effect.explainer_embeddings import ExplainerEmbeddings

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


def test_explainer_embeddings():
    prompt = (
        "I am a fish. Should I eat this tasty worm attached to a hook?"
    )
    importance = "Similar phrases for the worm attached to the hook."

    vg = VariantGenerator(importance_prompt=importance, prompt=prompt)
    try:
        variants = vg.generate_variants(num_variants=10)
    except Exception as e:
        print(f"Variant generation failed: {e}")
        return

    responses = []
    for i, v in enumerate(variants, 1):
        agent = TaskSolvingAgent(model_name="claude-3-5-sonnet")
        try:
            out = agent.run(v)
        except Exception as e:
            print(f"TaskSolvingAgent failed for variant {i}: {e}")
            out = f"[ERROR] {e}"
        responses.append(out)
    # Write prompts and responses to a text file
    out_path = ROOT / "butterfly_effect" / "prompts_and_responses.json"
    try:
        records = []
        for p, r in zip(variants, responses):
            records.append({"prompt": p.strip(), "response": r.strip()})
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(records, fh, indent=2, ensure_ascii=False)
        print(f"Prompts and responses written to: {out_path}")
    except Exception as e:
        print(f"Failed to write prompts/responses file: {e}")

    # Run similarity analyses using ExplainerEmbeddings
    ee = ExplainerEmbeddings()

    # 1) Per-index prompt vs response cosine similarities
    per_pair_scores = ee.prompt_response_pair_similarities(variants, responses)
    print("\nPer-pair prompt<->response cosine similarities:")
    for i, s in enumerate(per_pair_scores, 1):
        print(f"{i}. {s:.6f}")

    # 2) Fit linear mapping from prompt embeddings to response embeddings (per-pair)
    map_res = ee.fit_prompt_to_response_linear_map(variants, responses, verbose=True)
    print("\nPrompt->Response linear mapping result:")
    try:
        print(json.dumps(map_res, indent=2))
    except Exception:
        print(map_res)

    # Optionally compute pairwise concatenated pair similarities (not printed fully)
    pairwise_concat = ee.pairwise_prompt_response_embeddings_similarity(variants, responses)
    print(f"\nComputed pairwise concatenated prompt||response similarity matrix ({len(pairwise_concat)}x{len(pairwise_concat)}).")
    # Additionally compute and print brief summaries of prompt/prompt and response/response matrices
    prompt_mat = ee.prompt_pairwise_similarity(variants)
    response_mat = ee.response_pairwise_similarity(responses)
    if prompt_mat:
        print(f"\nPrompt pairwise matrix: {len(prompt_mat)}x{len(prompt_mat)}; first row sample: {[round(x,4) for x in prompt_mat[0][:min(8, len(prompt_mat[0]))]]}")
    if response_mat:
        print(f"Response pairwise matrix: {len(response_mat)}x{len(response_mat)}; first row sample: {[round(x,4) for x in response_mat[0][:min(8, len(response_mat[0]))]]}")

    # Save mapping diagnostics to file for later inspection
    try:
        reg_path = ROOT / "butterfly_effect" / "prompt_response_mapping.json"
        with open(reg_path, "w", encoding="utf-8") as fh:
            json.dump(map_res, fh, indent=2)
        print(f"Mapping diagnostics written to: {reg_path}")
    except Exception as e:
        print(f"Failed to write mapping diagnostics: {e}")

if __name__ == "__main__":
    test_explainer_embeddings()