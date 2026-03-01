import json
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


ZERO_SHOT_PROMPT_TEMPLATE = '''Identify all person names and email addresses in the following sentence.
Return a JSON list of objects with "entity" and "type" (PER or EMAIL).
If none, return [].

Sentence: "{sentence}"

Output:'''

FEW_SHOT_PROMPT_TEMPLATE = '''You are performing Named Entity Recognition (NER).

The dataset follows the BIO tagging scheme:
- B-PER: Beginning of a person's name
- I-PER: Continuation of a person's name
- B-EMAIL: Beginning of an email address
- I-EMAIL: Continuation of an email address
- O: Outside any entity

Your task:
Identify ALL person names and email addresses in the sentence.
Return ONLY a valid JSON list of objects with:
- "entity": exact text span from the sentence
- "type": either "PER" or "EMAIL"

Important rules:
- Extract the exact substring as it appears.
- Do NOT hallucinate entities.
- If no entities exist, return [].
- Do NOT explain your answer.
- Output JSON only.

Example 1:
Sentence: "John Smith emailed sarah@gmail.com yesterday."
Output:
[
  {{"entity": "John Smith", "type": "PER"}},
  {{"entity": "sarah@gmail.com", "type": "EMAIL"}}
]

Example 2:
Sentence: "Mary met Ahmed Khan in Islamabad."
Output:
[
  {{"entity": "Mary", "type": "PER"}},
  {{"entity": "Ahmed Khan", "type": "PER"}}
]

Example 3:
Sentence: "There are no entities here."
Output:
[]

Now analyze:

Sentence: "{sentence}"

Output:
'''


def load_llm(model_name, device):
    """Load a quantized causal LM for inference."""
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        device_map="auto"
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def build_prompt(sentence, few_shot=False):
    """Build the prompt for PII extraction."""
    template = FEW_SHOT_PROMPT_TEMPLATE if few_shot else ZERO_SHOT_PROMPT_TEMPLATE
    return template.format(sentence=sentence)


def parse_llm_output(output_text, tokens):
    """Parse LLM JSON output into BIO tags aligned with the original tokens."""
    tags = ["O"] * len(tokens)
    
    try:
        match = re.search(r'\[.*?\]', output_text, re.DOTALL)
        if not match:
            return tags
        entities = json.loads(match.group())
    except:
        return tags

    if not isinstance(entities, list):
        return tags

    for ent in entities:
        if not isinstance(ent, dict):
            continue

        text = ent.get("entity", "")
        etype = ent.get("type", "").upper()

        if etype not in ("PER", "EMAIL"):
            continue

        words = text.split()
        if not words:
            continue

        for i in range(len(tokens) - len(words) + 1):
            if tokens[i:i+len(words)] == words:
                tags[i] = f"B-{etype}"
                for j in range(1, len(words)):
                    tags[i+j] = f"I-{etype}"
                break

    return tags


def run_llm_inference(model, tokenizer, test_data, max_new_tokens=256, temperature=0.1, few_shot=False):
    """Run inference on test data using the LLM.

    Returns list of predicted BIO tag sequences (one per entry).
    """
    all_predictions = []
    malformed_count = 0

    for i, entry in enumerate(test_data):
        tokens = entry["tokens"]
        sentence = entry["sequence"]
        prompt = build_prompt(sentence, few_shot=few_shot)

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )

        # decode only the generated part (after the prompt)
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        output_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        pred_tags = parse_llm_output(output_text, tokens)

        # check if all O (possible malformed output)
        if all(t == "O" for t in pred_tags) and any(
            t != "O" for t in entry["ner_tags"]
        ):
            malformed_count += 1

        all_predictions.append(pred_tags)

        if (i + 1) % 100 == 0:
            print(f"    Processed {i+1}/{len(test_data)} entries...")

    print(f"  Total entries: {len(test_data)}")
    print(f"  Potentially malformed outputs: {malformed_count}")

    return all_predictions
