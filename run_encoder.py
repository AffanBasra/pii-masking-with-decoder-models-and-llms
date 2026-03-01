import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(__file__))

from src.utils import load_config, set_seed, get_device, get_label_map
from src.data.loader import load_json_data
from src.models.encoder import train_encoder_model


def main():
    parser = argparse.ArgumentParser(description="Fine-tune encoder model for NER")
    parser.add_argument("--model", type=str, default=None,
                        help="Model name (e.g. bert-base-cased). If not set, trains all models in config.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()

    config = load_config()
    set_seed(config["data"]["random_seed"])
    device = get_device()
    print(f"Using device: {device}")

    label2id, id2label = get_label_map(config)

    # override config with CLI args if provided
    if args.epochs:
        config["encoder"]["epochs"] = args.epochs
    if args.lr:
        config["encoder"]["learning_rate"] = args.lr
    if args.batch_size:
        config["encoder"]["batch_size"] = args.batch_size

    # load processed data
    processed_dir = config["data"]["processed_dir"]
    train_data = load_json_data(os.path.join(processed_dir, "train.json"))
    val_data = load_json_data(os.path.join(processed_dir, "val.json"))
    print(f"Train: {len(train_data)} entries, Val: {len(val_data)} entries")

    output_dir = os.path.join("results", "encoder_models")
    os.makedirs(output_dir, exist_ok=True)

    # determine which models to train
    models = [args.model] if args.model else config["encoder"]["models"]

    for model_name in models:
        train_encoder_model(
            model_name=model_name,
            train_data=train_data,
            val_data=val_data,
            label2id=label2id,
            id2label=id2label,
            config=config,
            device=device,
            output_dir=output_dir
        )

    print("\nAll encoder models trained!")


if __name__ == "__main__":
    main()
