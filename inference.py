import os
import sys
import json
import re
import argparse
import torch
from transformers import pipeline

sys.path.insert(0, os.path.dirname(__file__))
from src.utils import load_config, get_device
from src.models.llm import build_prompt


def load_encoder(model_dir, device):
    """Load an encoder model using HF pipeline."""
    # device argument for pipeline: device=0 for cuda, -1 for cpu
    device_id = 0 if "cuda" in str(device) else -1
    return pipeline("ner", model=model_dir, tokenizer=model_dir, aggregation_strategy="simple", device=device_id)


def mask_with_encoder(ner_pipe, text):
    """Mask PII in text using the TokenClassification pipeline."""
    entities = ner_pipe(text)
    
    # Extract only PER and EMAIL intervals
    intervals = []
    for ent in entities:
        if ent["entity_group"] in ("PER", "EMAIL"):
            intervals.append((ent["start"], ent["end"]))
            
    if not intervals:
        return text
        
    # Merge contiguous or overlapping intervals
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for current in intervals[1:]:
        previous = merged[-1]
        # We use previous[1] + 1 to also merge entities separated by just a space or touching
        if current[0] <= previous[1] + 1:
            merged[-1] = (previous[0], max(previous[1], current[1]))
        else:
            merged.append(current)
            
    # Sort in reverse order by start index so replacing doesn't alter string indices for earlier entities
    merged.sort(key=lambda x: x[0], reverse=True)
    
    masked_text = text
    for start, end in merged:
        # Some tokenizers (like DeBERTa's SentencePiece) strip leading/trailing spaces from entities
        # which causes the [REDACTED] tag to stick to adjacent words.
        # We need to manually check if the character before 'start' is a space 
        # and if the string we are replacing (text[start:end]) also has a space.
        
        prefix_space = ""
        suffix_space = ""
        
        # If the start index isn't 0 and the character before it is a space, but the entity itself doesn't start with one
        if start > 0 and text[start-1] == ' ' and text[start] != ' ':
            prefix_space = " "
            
        # If the end index isn't the end of string and the character after it is a space, but entity doesn't end in one
        if end < len(text) and text[end] == ' ' and text[end-1] != ' ':
            suffix_space = " "
            
        # Alternatively, since we are doing slicing `text[:start] + "[REDACTED]" + text[end:]`, 
        # the spaces outside the `start` and `end` bounds SHOULD be preserved.
        # The issue is that the predicted `start` for DeBERTa models might actually include the preceding space in its token,
        # but the entity string strips it. We can check if `text[start]` is a space separator and just push the `start` bound + 1.
        if text[start] == ' ':
            start += 1
            
        if end < len(text) and text[end-1] == ' ':
            end -= 1
            
        masked_text = masked_text[:start] + "[REDACTED]" + masked_text[end:]
        
    return masked_text


def load_llm(model_name, device):
    """Load the LLM and Tokenizer."""
    from src.models.llm import load_llm as llm_loader
    return llm_loader(model_name, device)


def mask_with_llm(model, tokenizer, text, few_shot=False):
    """Mask PII in text using the generative capabilities of an LLM."""
    prompt = build_prompt(text, few_shot=few_shot)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )
    
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    output_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    
    try:
        match = re.search(r'\[.*?\]', output_text, re.DOTALL)
        if match:
            entities = json.loads(match.group())
        else:
            entities = []
    except:
        entities = []
        
    masked_text = text
    if isinstance(entities, list):
        # Place longest substrings first to avoid partial overlap replacements
        entities = sorted(entities, key=lambda x: len(x.get("entity", "")), reverse=True)
        for ent in entities:
            if not isinstance(ent, dict):
                continue
            etype = ent.get("type", "").upper()
            if etype in ("PER", "EMAIL"):
                entity_text = ent.get("entity", "")
                if entity_text and entity_text in masked_text:
                    masked_text = masked_text.replace(entity_text, "[REDACTED]")
                    
    return masked_text


def main():
    parser = argparse.ArgumentParser(description="Run PII Masking Inference on arbitrary text")
    parser.add_argument("--model_type", type=str, choices=["encoder", "llm"], required=True, 
                        help="Type of model to use")
    parser.add_argument("--model_name", type=str, required=True,
                        help="Exact model name or path (e.g. 'bert-base-cased' or 'meta-llama/Llama-3.2-1B-Instruct')")
    parser.add_argument("--text", type=str, required=True, help="Input text to mask")
    parser.add_argument("--few_shot", action="store_true", help="Use few-shot prompt (only for LLMs)")
    
    args = parser.parse_args()
    device = get_device()
    
    print(f"\n[{args.model_type.upper()}] Loading model: {args.model_name}...")
    
    if args.model_type == "encoder":
        model_dir = os.path.join("results", "encoder_models", args.model_name.replace("/", "_"))
        if not os.path.exists(model_dir):
            print(f"Error: Model directory not found. Please ensure it was trained: {model_dir}")
            sys.exit(1)
        pipeline = load_encoder(model_dir, device)
        masked_text = mask_with_encoder(pipeline, args.text)
    else:
        model, tokenizer = load_llm(args.model_name, device)
        masked_text = mask_with_llm(model, tokenizer, args.text, few_shot=args.few_shot)
        
    print(f"\n{'-'*60}")
    print(f"Original Text: {args.text}")
    print(f"Masked Text:   {masked_text}")
    print(f"{'-'*60}\n")


if __name__ == '__main__':
    main()
