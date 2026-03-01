import torch
from torch.utils.data import Dataset


def align_labels_with_tokens(word_ids, labels, label2id):
    """Align word-level NER labels with subword tokens.

    For each subword token:
    - If it's a special token (word_id is None): label = -100
    - If it's the first subword of a word: use the word's label
    - If it's a continuation subword: label = -100 (ignored in loss)
    """
    aligned = []
    prev_word_id = None
    for word_id in word_ids:
        if word_id is None:
            aligned.append(-100)
        elif word_id != prev_word_id:
            aligned.append(label2id[labels[word_id]])
        else:
            aligned.append(-100)
        prev_word_id = word_id
    return aligned


class NERDataset(Dataset):
    """PyTorch dataset for token classification."""

    def __init__(self, data, tokenizer, label2id, max_length=128):
        self.data = data
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]
        tokens = entry["tokens"]
        ner_tags = entry["ner_tags"]

        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        word_ids = encoding.word_ids(batch_index=0)
        labels = align_labels_with_tokens(word_ids, ner_tags, self.label2id)

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(labels, dtype=torch.long)
        }
