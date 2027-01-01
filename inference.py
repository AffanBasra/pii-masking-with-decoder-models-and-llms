import os
import sys
import argparse
import torch
from transformers import pipeline

sys.path.insert(0, os.path.dirname(__file__))
from src.utils import load_config, get_device
from src.models.llm import build_prompt
from src.masking import find_spans, mask_spans, parse_entities


def load_encoder(model_dir, device):
    """Load an encoder model using HF pipeline."""
    # device argument for pipeline: device=0 for cuda, -1 for cpu
    device_id = 0 if "cuda" in str(device) else -1
    return pipeline("ner", model=model_dir, tokenizer=model_dir, aggregation_strategy="simple", device=device_id)


def mask_with_encoder(ner_pipe, text):
    """Mask PII in text using the TokenClassification pipeline."""
    entities = ner_pipe(text)
    
    spans = [(ent["start"], ent["end"]) for ent in entities if ent["entity_group"] in ("PER", "EMAIL")]
    return mask_spans(text, spans)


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
    
    return mask_spans(text, find_spans(text, parse_entities(output_text)))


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
