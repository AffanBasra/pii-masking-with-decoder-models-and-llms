from collections import Counter
from seqeval.metrics import precision_score, recall_score, f1_score, classification_report


def compute_metrics(true_labels, pred_labels):
    """Compute entity-level and token-level metrics.

    Args:
        true_labels: list of list of BIO tag strings
        pred_labels: list of list of BIO tag strings

    Returns:
        dict with overall and per-entity metrics
    """
    # entity-level metrics via seqeval
    overall_p = precision_score(true_labels, pred_labels)
    overall_r = recall_score(true_labels, pred_labels)
    overall_f1 = f1_score(true_labels, pred_labels)

    report = classification_report(true_labels, pred_labels, output_dict=True)

    # token-level accuracy, FPR, FNR
    flat_true = [t for seq in true_labels for t in seq]
    flat_pred = [t for seq in pred_labels for t in seq]

    total = len(flat_true)
    correct = sum(1 for t, p in zip(flat_true, flat_pred) if t == p)
    accuracy = correct / total if total > 0 else 0.0

    # FPR: tokens that are O in ground truth but predicted as an entity
    true_negatives = sum(1 for t in flat_true if t == "O")
    false_positives = sum(1 for t, p in zip(flat_true, flat_pred) if t == "O" and p != "O")
    fpr = false_positives / true_negatives if true_negatives > 0 else 0.0

    # FNR: tokens that are entities in ground truth but predicted as O
    true_positives_total = sum(1 for t in flat_true if t != "O")
    false_negatives = sum(1 for t, p in zip(flat_true, flat_pred) if t != "O" and p == "O")
    fnr = false_negatives / true_positives_total if true_positives_total > 0 else 0.0

    return {
        "accuracy": accuracy,
        "fpr": fpr,
        "fnr": fnr,
        "precision": overall_p,
        "recall": overall_r,
        "f1": overall_f1,
        "classification_report": report
    }


def print_metrics(metrics, model_name):
    """Pretty-print the evaluation metrics."""
    print(f"\n{'='*50}")
    print(f"  Results: {model_name}")
    print(f"{'='*50}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  FPR:       {metrics['fpr']:.4f}")
    print(f"  FNR:       {metrics['fnr']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1']:.4f}")

    report = metrics.get("classification_report", {})
    for entity_type in ["PER", "EMAIL"]:
        if entity_type in report:
            r = report[entity_type]
            print(f"\n  {entity_type}:")
            print(f"    Precision: {r['precision']:.4f}")
            print(f"    Recall:    {r['recall']:.4f}")
            print(f"    F1:        {r['f1-score']:.4f}")
            print(f"    Support:   {r['support']}")

    print(f"{'='*50}\n")
