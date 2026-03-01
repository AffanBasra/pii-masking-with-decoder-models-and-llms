# PII Masking Pipeline

An automated, privacy-compliant machine learning pipeline designed to detect and mask Personally Identifiable Information (PII) — specifically **Person Names** and **Email Addresses** — from raw text. 

This project was built to compare two distinct ML architectures for compliance redaction:
1. **Fine-Tuned Encoder Transformers** (BERT, DistilBERT, DeBERTa-v3)
2. **Quantized Generative LLMs** (LLaMA-3.2, Qwen-2.5, Gemma-2) via Zero-Shot and Few-Shot Prompting.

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

## 🔍 Local Inference (`inference.py`)

You can test the trained models natively against any arbitrary string using the custom `inference.py` script. It intelligently merges subword boundaries and protects spacing. 

**Using a Fine-Tuned Encoder:**
```bash
python inference.py --model_type encoder --model_name bert-base-cased --text "Call Dr. John Smith at john.smith@clinic.com for your appointment."

# Output: Call Dr. [REDACTED] at [REDACTED].com for your appointment.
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
│   └── models/            # Encoder loops & LLM formatting/Regex prompt pipelines
├── results/               # Saved Model Weights, Evaluation CSVs, and Comparison Plots
├── run_*.py               # Entry-point pipeline execution scripts
├── inference.py           # On-demand local masking interface
```

✅ **Configuration Note:** All hyperparameters, including learning rates, Early Stopping patience, 4-bit quantization flags, and the empirical 20% email injection ratio, are centrally managed via `configs/config.yaml`.
