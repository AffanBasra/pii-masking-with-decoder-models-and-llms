# PII Masking Pipeline

A machine learning pipeline that finds and masks Personally Identifiable Information (PII) — specifically **Person Names** and **Email Addresses** — from raw text. 

This project was built to compare two distinct ML architectures for compliance redaction:
1. **Fine-Tuned Encoder Transformers** (BERT, DistilBERT, DeBERTa-v3)
2. **Quantized Generative LLMs** (LLaMA-3.2, Qwen-2.5, Gemma-2) via Zero-Shot and Few-Shot Prompting.

## 📊 Results

Fine-tuned models on the test set (names, plus emails added by the data step):

| Model | Precision | Recall | F1 |
|---|---|---|---|
| bert-base-cased | 0.983 | 0.986 | **0.985** |
| microsoft/deberta-v3-small | 0.981 | 0.983 | 0.982 |
| distilbert-base-cased | 0.982 | 0.978 | 0.980 |

**The LLM rows are not a result yet.** `results/comparison.csv` also lists Qwen-2.5 and Gemma-2 at 0.60 F1. Those come from 10 sentences only, and the two saved prediction files are identical, so they need a full run before anyone compares them with the models above. They were also made before the fix that tags every mention of a name.

The emails are synthetic: each one is built from a name in the sentence and placed in brackets after it. Real emails show up in messier places, so expect lower scores on real text.

## 🚀 Setup

Ensure you have a modern GPU with CUDA enabled for efficient training and 4-bit quantization inference.

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate 

pip install -r requirements.txt
```

## 🛠️ Pipeline Usage

Run the pipeline steps sequentially to replicate the results:

```bash
# 1. Prepare data (Injects synthetic emails contextually, creates train/val/test splits safely)
python run_data_prep.py

# 2. Train and Fine-tune the Encoder models natively 
python run_encoder.py

# 3. Run LLM Inference (Outputs local JSON parsed predictions)
python run_llm.py 
# Or run with the Few-Shot BIO-aware logic included:
python run_llm.py --few_shot

# 4. Evaluate and Compare All Models (Generates CSV and Bar Charts in /results)
python run_evaluation.py
```

Run the tests. They need no GPU and no model:

```bash
pip install pytest
python -m pytest
```

## 🔍 Local Inference (`inference.py`)

You can test the trained models natively against any arbitrary string using the custom `inference.py` script. It joins split words, keeps the spacing, and masks the rest of an email address when the model finds only part of it. 

**Using a Fine-Tuned Encoder:**
```bash
python inference.py --model_type encoder --model_name bert-base-cased --text "Call Dr. John Smith at john.smith@clinic.com for your appointment."

# Output: Call Dr. [REDACTED] at [REDACTED] for your appointment.
```

**Using a Generative LLM (Zero-Shot or Few-Shot):**
```bash
python inference.py --model_type llm --model_name meta-llama/Llama-3.2-1B-Instruct --text "Please email your resume to hr@company.com and cc Alex." --few_shot

# Output: Please email your resume to [REDACTED] and cc [REDACTED].
```

## 📂 Project Structure

```text
├── configs/config.yaml    # Hyperparameters, paths, & injection ratios
├── data/
│   ├── raw/               # Root dataset (WikiNeural)
│   └── processed/         # Synthetic email injected + Tokenized splits
├── src/
│   ├── data/              # Dataloaders, token aligners, synthetic email injectors
│   ├── evaluation/        # Strict sequence evaluation (seqeval) tools
│   ├── models/            # Encoder loops & LLM prompts
│   └── masking.py         # Reads model answers and masks the text
├── tests/                 # Tests for masking.py
├── results/               # Saved Model Weights, Evaluation CSVs, and Comparison Plots
├── run_*.py               # Entry-point pipeline execution scripts
├── inference.py           # On-demand local masking interface
```

✅ **Configuration Note:** All hyperparameters, including learning rates, Early Stopping patience, 4-bit quantization flags, and the empirical 20% email injection ratio, are centrally managed via `configs/config.yaml`.
