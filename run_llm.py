import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(__file__))

from src.utils import load_config, set_seed, get_device, get_label_map
from src.data.loader import load_json_data
from src.models.llm import load_llm, run_llm_inference


def main():
    parser = argparse.ArgumentParser(description="Run zero-shot PII masking with LLM")
    parser.add_argument("--model", type=str, default=None,
                        help="Model name. If not set, runs all models in config.")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit number of test samples (for quick testing)")
    parser.add_argument("--few_shot", action="store_true",
                        help="Run few-shot BIO-aware inference instead of zero-shot")
    args = parser.parse_args()

    config = load_config()
    set_seed(config["data"]["random_seed"])
    device = get_device()
    print(f"Using device: {device}")

    # load processed test data
    processed_dir = config["data"]["processed_dir"]
    test_data = load_json_data(os.path.join(processed_dir, "test.json"))

    if args.max_samples:
        test_data = test_data[:args.max_samples]
        print(f"Using first {args.max_samples} samples for testing")

    print(f"Test: {len(test_data)} entries")

    output_dir = os.path.join("results", "llm_predictions")
    os.makedirs(output_dir, exist_ok=True)

    models = [args.model] if args.model else config["llm"]["models"]

    for model_name in models:
        prefix_msg = "LLM (Few-Shot BIO-Aware)" if args.few_shot else "LLM (Zero-Shot)"
        print(f"\n{'='*60}")
        print(f"  {prefix_msg}: {model_name}")
        print(f"{'='*60}")

        model, tokenizer = load_llm(model_name, device)

        predictions = run_llm_inference(
            model, tokenizer, test_data,
            max_new_tokens=config["llm"]["max_new_tokens"],
            temperature=config["llm"]["temperature"],
            few_shot=args.few_shot
        )

        # save predictions
        safe_name = model_name.replace("/", "_")
        suffix = "_fewshot_predictions.json" if args.few_shot else "_predictions.json"
        pred_path = os.path.join(output_dir, f"{safe_name}{suffix}")
        with open(pred_path, "w") as f:
            json.dump(predictions, f, indent=2)
        print(f"  Saved predictions to {pred_path}")

        # free GPU memory before loading next model
        del model, tokenizer
        import torch
        torch.cuda.empty_cache()

    print("\nAll LLM inferences complete!")


if __name__ == "__main__":
    main()
