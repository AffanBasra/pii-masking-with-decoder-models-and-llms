import json
from collections import Counter


def load_json_data(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def print_data_stats(data, name="Dataset"):
    print(f"\n{'='*50}")
    print(f"  {name} Statistics")
    print(f"{'='*50}")
    print(f"  Total entries:  {len(data)}")

    tag_counts = Counter()
    for entry in data:
        tag_counts.update(entry["ner_tags"])
    print(f"  Tag distribution:")
    for tag, count in sorted(tag_counts.items(), key=lambda x: -x[1]):
        print(f"    {tag:>10}: {count:>8}")

    langs = Counter(entry["lang"] for entry in data)
    print(f"  Languages: {dict(langs)}")

    avg_len = sum(len(entry["tokens"]) for entry in data) / len(data)
    print(f"  Avg tokens/entry: {avg_len:.1f}")

    has_email = sum(1 for entry in data if "B-EMAIL" in entry["ner_tags"])
    print(f"  Entries with email: {has_email}")
    print(f"{'='*50}\n")

    return tag_counts


def save_json_data(data, filepath):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(data)} entries to {filepath}")
