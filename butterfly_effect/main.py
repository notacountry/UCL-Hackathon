import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from variant_generator import VariantGenerator

def main():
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


if __name__ == "__main__":
    main()