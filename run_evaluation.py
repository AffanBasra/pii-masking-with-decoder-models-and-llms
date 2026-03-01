import os
import sys
import json
import argparse
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

from src.utils import load_config, set_seed, get_device, get_label_map
from src.data.loader import load_json_data
from src.data.tokenizer_utils import NERDataset
from src.models.encoder import predict_with_encoder
from src.evaluation.metrics import compute_metrics, print_metrics


def evaluate_encoder_models(config, test_data, label2id, id2label, device):
    """Evaluate all trained encoder models on test data."""
    results = {}
    models_dir = os.path.join("results", "encoder_models")

    for model_name in config["encoder"]["models"]:
        safe_name = model_name.replace("/", "_")
        model_dir = os.path.join(models_dir, safe_name)

        if not os.path.exists(model_dir):
            print(f"  Skipping {model_name} - no saved model found")
            continue

        print(f"  Evaluating: {model_name}")
        metrics = predict_with_encoder(model_dir, test_data, label2id, id2label, config, device)

        eval_metrics = compute_metrics(metrics["labels"], metrics["predictions"])
        print_metrics(eval_metrics, model_name)
        results[model_name] = eval_metrics

    return results


def evaluate_llm_models(config, test_data):
    """Evaluate all LLM predictions on test data."""
    results = {}
    preds_dir = os.path.join("results", "llm_predictions")

    # extract ground truth tags
    true_labels = [entry["ner_tags"] for entry in test_data]

    for model_name in config["llm"]["models"]:
        safe_name = model_name.replace("/", "_")
        
        for suffix, approach_name in [("_predictions.json", "LLM (zero-shot)"), ("_fewshot_predictions.json", "LLM (few-shot)")]:
            pred_path = os.path.join(preds_dir, f"{safe_name}{suffix}")

            if not os.path.exists(pred_path):
                # print(f"  Skipping {model_name} {approach_name} - no predictions found")
                continue

            display_name = f"{model_name} ({'few-shot' if 'fewshot' in suffix else 'zero-shot'})"
            print(f"  Evaluating: {display_name}")
            with open(pred_path, "r") as f:
                pred_labels = json.load(f)

            # ensure pred_labels match test_data length token-by-token
            if len(pred_labels) != len(true_labels):
                print(f"    Warning: prediction count ({len(pred_labels)}) != "
                      f"test count ({len(true_labels)})")
                min_len = min(len(pred_labels), len(true_labels))
                pred_labels = pred_labels[:min_len]
                true_labels_subset = true_labels[:min_len]
            else:
                true_labels_subset = true_labels
                
            # Ensure individual token sequence lengths match exactly
            for i in range(len(pred_labels)):
                if len(pred_labels[i]) < len(true_labels_subset[i]):
                    # Pad with 'O' if prediction is too short
                    pred_labels[i].extend(['O'] * (len(true_labels_subset[i]) - len(pred_labels[i])))
                elif len(pred_labels[i]) > len(true_labels_subset[i]):
                    # Truncate if prediction is too long
                    pred_labels[i] = pred_labels[i][:len(true_labels_subset[i])]

            eval_metrics = compute_metrics(true_labels_subset, pred_labels)
            eval_metrics["approach"] = approach_name
            print_metrics(eval_metrics, display_name)
            results[display_name] = eval_metrics

    return results


def create_comparison_table(encoder_results, llm_results, output_dir):
    """Create and save a comparison table of all models."""
    rows = []
    for name, m in {**encoder_results, **llm_results}.items():
        approach = m.get("approach", "Encoder (fine-tuned)")
        rows.append({
            "Model": name,
            "Approach": approach,
            "Accuracy": f"{m['accuracy']:.4f}",
            "FPR": f"{m['fpr']:.4f}",
            "FNR": f"{m['fnr']:.4f}",
            "Precision": f"{m['precision']:.4f}",
            "Recall": f"{m['recall']:.4f}",
            "F1": f"{m['f1']:.4f}",
        })

    df = pd.DataFrame(rows)
    print("\n" + "="*80)
    print("  Model Comparison")
    print("="*80)
    print(df.to_string(index=False))

    csv_path = os.path.join(output_dir, "comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  Saved to {csv_path}")

    return df


def plot_comparison(encoder_results, llm_results, output_dir):
    """Generate comparison bar charts."""
    all_results = {**encoder_results, **llm_results}
    model_names = list(all_results.keys())
    # shorten names for display
    short_names = [n.split("/")[-1] if "/" in n else n for n in model_names]

    metrics_to_plot = ["precision", "recall", "f1", "accuracy"]

    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(16, 5))
    fig.suptitle("Model Comparison", fontsize=14, fontweight="bold")

    colors = []
    for name in model_names:
        if name in encoder_results:
            colors.append("#2196F3")
        elif "few-shot" in name:
            colors.append("#4CAF50")
        else:
            colors.append("#FF9800")

    for ax, metric in zip(axes, metrics_to_plot):
        values = [all_results[n][metric] for n in model_names]
        bars = ax.bar(short_names, values, color=colors)
        ax.set_title(metric.capitalize())
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis='x', rotation=45)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha='center', va='bottom', fontsize=8)

    # legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2196F3", label="Encoder (fine-tuned)"),
        Patch(facecolor="#FF9800", label="LLM (zero-shot)"),
        Patch(facecolor="#4CAF50", label="LLM (few-shot)")
    ]
    fig.legend(handles=legend_elements, loc="upper right")

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "comparison.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved plot to {plot_path}")


def main():
    config = load_config()
    set_seed(config["data"]["random_seed"])
    device = get_device()
    print(f"Using device: {device}")

    label2id, id2label = get_label_map(config)

    # load test data
    processed_dir = config["data"]["processed_dir"]
    test_data = load_json_data(os.path.join(processed_dir, "test.json"))
    print(f"Test data: {len(test_data)} entries")

    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    # evaluate encoder models
    print("\n--- Encoder Models ---")
    encoder_results = evaluate_encoder_models(config, test_data, label2id, id2label, device)

    # evaluate LLM models
    print("\n--- LLM Models ---")
    llm_results = evaluate_llm_models(config, test_data)

    # comparison
    if encoder_results or llm_results:
        create_comparison_table(encoder_results, llm_results, output_dir)
        plot_comparison(encoder_results, llm_results, output_dir)

    # save all results
    all_results_clean = {}
    for name, m in {**encoder_results, **llm_results}.items():
        all_results_clean[name] = {
            k: v for k, v in m.items()
            if k != "classification_report"
        }
    with open(os.path.join(output_dir, "all_results.json"), "w") as f:
        json.dump(all_results_clean, f, indent=2)

    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
