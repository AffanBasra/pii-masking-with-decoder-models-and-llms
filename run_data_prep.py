import os
import sys
import random

sys.path.insert(0, os.path.dirname(__file__))

from src.utils import load_config, set_seed
from src.data.loader import load_json_data, print_data_stats, save_json_data
from src.data.email_injector import inject_emails


def split_train_val(data, val_ratio, seed):
    """Split data into train and validation sets.

    Stratifies by entity type so val set gets proportional email, PER, and O-only entries.
    """
    random.seed(seed)

    has_email = [e for e in data if "B-EMAIL" in e["ner_tags"]]
    has_per_only = [e for e in data if "B-PER" in e["ner_tags"] and "B-EMAIL" not in e["ner_tags"]]
    no_entities = [e for e in data if "B-PER" not in e["ner_tags"] and "B-EMAIL" not in e["ner_tags"]]

    random.shuffle(has_email)
    random.shuffle(has_per_only)
    random.shuffle(no_entities)

    val_email = int(len(has_email) * val_ratio)
    val_per = int(len(has_per_only) * val_ratio)
    val_none = int(len(no_entities) * val_ratio)

    val_data = has_email[:val_email] + has_per_only[:val_per] + no_entities[:val_none]
    train_data = has_email[val_email:] + has_per_only[val_per:] + no_entities[val_none:]

    random.shuffle(val_data)
    random.shuffle(train_data)

    return train_data, val_data


def main():
    config = load_config()
    seed = config["data"]["random_seed"]
    set_seed(seed)

    raw_dir = config["data"]["raw_dir"]
    processed_dir = config["data"]["processed_dir"]
    os.makedirs(processed_dir, exist_ok=True)

    # Step 1: Load raw data
    print("Loading raw data...")
    train_raw = load_json_data(os.path.join(raw_dir, "data.json"))
    test_raw = load_json_data(os.path.join(raw_dir, "test_data.json"))

    print_data_stats(train_raw, "Raw Training Data")
    print_data_stats(test_raw, "Raw Test Data")

    # Step 2: Inject emails
    print("Injecting synthetic emails into training data...")
    train_with_emails = inject_emails(
        train_raw,
        injection_rate=config["data"]["email_injection_rate"],
        seed=seed
    )

    print("Injecting synthetic emails into test data...")
    test_with_emails = inject_emails(
        test_raw,
        injection_rate=config["data"]["email_injection_rate"],
        seed=seed + 1  # different seed so test emails differ from train
    )

    # Step 3: Split training data into train/val
    print("\nSplitting training data into train/val...")
    train_data, val_data = split_train_val(
        train_with_emails,
        val_ratio=config["data"]["val_split_ratio"],
        seed=seed
    )

    # Step 4: Print stats after processing
    print_data_stats(train_data, "Processed Training Data")
    print_data_stats(val_data, "Processed Validation Data")
    print_data_stats(test_with_emails, "Processed Test Data")

    # Step 5: Sanity checks
    for name, dataset in [("train", train_data), ("val", val_data), ("test", test_with_emails)]:
        for i, entry in enumerate(dataset):
            assert len(entry["tokens"]) == len(entry["ner_tags"]), \
                f"{name}[{i}]: token/tag length mismatch"
        has_email = sum(1 for e in dataset if "B-EMAIL" in e["ner_tags"])
        print(f"  {name}: {has_email} entries with B-EMAIL")

    # Step 6: Save processed data
    save_json_data(train_data, os.path.join(processed_dir, "train.json"))
    save_json_data(val_data, os.path.join(processed_dir, "val.json"))
    save_json_data(test_with_emails, os.path.join(processed_dir, "test.json"))

    print("\nData preparation complete!")


if __name__ == "__main__":
    main()
