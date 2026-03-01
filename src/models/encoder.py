import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, get_linear_schedule_with_warmup

from src.data.loader import load_json_data
from src.data.tokenizer_utils import NERDataset


def train_encoder_model(model_name, train_data, val_data, label2id, id2label, config, device, output_dir):
    """Train a single encoder model for token classification."""

    print(f"\n{'='*60}")
    print(f"  Training: {model_name}")
    print(f"{'='*60}")

    max_length = config["encoder"]["max_seq_length"]
    batch_size = config["encoder"]["batch_size"]
    epochs = config["encoder"]["epochs"]
    lr = config["encoder"]["learning_rate"]
    weight_decay = config["encoder"]["weight_decay"]
    warmup_ratio = config["encoder"]["warmup_ratio"]
    patience = config["encoder"]["early_stopping_patience"]

    # load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id
    )
    model.to(device)

    # create datasets and dataloaders
    train_dataset = NERDataset(train_data, tokenizer, label2id, max_length)
    val_dataset = NERDataset(val_data, tokenizer, label2id, max_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # training loop
    best_val_f1 = 0.0
    epochs_no_improve = 0
    training_log = []

    for epoch in range(epochs):
        # --- train ---
        model.train()
        total_loss = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        # --- validate ---
        val_metrics = evaluate_model(model, val_loader, id2label, device)

        log_entry = {
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_f1": val_metrics["overall_f1"],
            "val_precision": val_metrics["overall_precision"],
            "val_recall": val_metrics["overall_recall"],
        }
        training_log.append(log_entry)

        print(f"  Epoch {epoch+1}/{epochs}  |  "
              f"Loss: {avg_train_loss:.4f}  |  "
              f"Val F1: {val_metrics['overall_f1']:.4f}  |  "
              f"Val P: {val_metrics['overall_precision']:.4f}  |  "
              f"Val R: {val_metrics['overall_recall']:.4f}")

        # early stopping check
        if val_metrics["overall_f1"] > best_val_f1:
            best_val_f1 = val_metrics["overall_f1"]
            epochs_no_improve = 0
            # save best model
            model_save_dir = os.path.join(output_dir, model_name.replace("/", "_"))
            os.makedirs(model_save_dir, exist_ok=True)
            model.save_pretrained(model_save_dir)
            tokenizer.save_pretrained(model_save_dir)
            print(f"    -> Saved best model (F1: {best_val_f1:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"    -> Early stopping at epoch {epoch+1}")
                break

    # save training log
    log_path = os.path.join(output_dir, f"{model_name.replace('/', '_')}_log.json")
    with open(log_path, "w") as f:
        json.dump(training_log, f, indent=2)

    return training_log


def evaluate_model(model, dataloader, id2label, device):
    """Run evaluation on a dataloader, return entity-level metrics."""
    from seqeval.metrics import precision_score, recall_score, f1_score

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1)

            # convert to label strings, ignoring -100
            for i in range(labels.shape[0]):
                pred_seq = []
                label_seq = []
                for j in range(labels.shape[1]):
                    if labels[i][j].item() != -100:
                        pred_seq.append(id2label[preds[i][j].item()])
                        label_seq.append(id2label[labels[i][j].item()])
                all_preds.append(pred_seq)
                all_labels.append(label_seq)

    overall_p = precision_score(all_labels, all_preds)
    overall_r = recall_score(all_labels, all_preds)
    overall_f1 = f1_score(all_labels, all_preds)

    return {
        "overall_precision": overall_p,
        "overall_recall": overall_r,
        "overall_f1": overall_f1,
        "predictions": all_preds,
        "labels": all_labels
    }


def predict_with_encoder(model_dir, test_data, label2id, id2label, config, device):
    """Load a saved model and predict on test data."""
    max_length = config["encoder"]["max_seq_length"]
    batch_size = config["encoder"]["batch_size"]

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    model.to(device)

    test_dataset = NERDataset(test_data, tokenizer, label2id, max_length)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    metrics = evaluate_model(model, test_loader, id2label, device)
    return metrics
