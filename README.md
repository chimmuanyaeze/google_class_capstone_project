# google_class_capstone_project
The implementation of Google capstone project
# Conversational AI Data Pipeline: Africa Galore Food Q&A

An end-to-end data engineering and preprocessing pipeline that transforms raw descriptive paragraphs from the **Africa Galore** dataset into clean, instruction-tuned Q&A pairs ready for LLM fine-tuning (e.g., LoRA with Gemma 3-1B).

## Project Overview

Large Language Models require high-quality, consistently formatted conversational data to perform well during supervised fine-tuning. This project demonstrates a two-stage pipeline implemented in Python and Pandas:

1. **Synthetic Data Generation (`africa_galore_qa_food.jsonl`)**: Programmatically converts paragraph descriptions into diverse, region-aware prompt–response pairs mapped to United Nations M49 African geographic regions.
2. **Data Cleaning, Validation & Formatting**: Audits and repairs real-world data quality issues, creates a reproducible 80/20 train/test split, and exports instruction-tuning JSONL files (`{"input": "...", "output": "..."}`).

## Key Data Engineering & Quality Fixes

During pipeline auditing, several subtle defects from naïve text generation were identified and systematically resolved:

* **Sentence-Boundary Truncation Repair (`fix_truncated_sentence`)**: The initial 400-character slice cut off descriptions mid-sentence. Replaced with boundary-aware trimming that snaps each response back to the last complete sentence (`.`, `!`, `?`).
* **Substring Collision & Entity Disambiguation (`fix_country_mismatch`)**: Naïve substring matching (`country.lower() in text`) caused geographic mislabels (e.g., `"Niger"` matching `"Nigeria"`, and `"Congo"` matching `"Democratic Republic of the Congo"`). Implemented regex word-boundary checks (`\b...\b`) to correct labels across the `prompt`, `response`, and `meta` fields.
* **Noise & Artifact Removal**: Applied HTML tag/entity stripping (`clean_html`), Unicode symbol filtering (`clean_unicode`), and whitespace normalization while preserving original columns (`prompt_original`, `response_original`) for auditability.
* **Deduplication & Empty-Row Filtering**: Dropped empty or whitespace-only rows post-cleaning and removed exact `(prompt, response)` duplicates prior to splitting.

## Tech Stack

* **Language & Environment**: Python 3, Google Colab
* **Data Processing**: Pandas, NumPy, Regular Expressions (`re`), `unicodedata`
* **ML & Splitting**: Scikit-learn (`train_test_split`), Keras, KerasNLP, JAX
* **Storage Format**: JSON Lines (`.jsonl`)

## Repository Structure

```text
├── notebooks/
│   ├── 01_data_generation.ipynb      # Converts raw Africa Galore JSON to Q&A pairs
│   └── 02_data_preparation.ipynb     # Cleans, validates, splits, and formats for fine-tuning
├── data/
│   ├── africa_galore_qa_food.jsonl   # Intermediate generated Q&A dataset
│   ├── conversational_training_data.jsonl  # 80% formatted training split
│   └── conversational_test_data.jsonl      # 20% formatted test split
└── README.md
```

## Output Format

Each record in the final training and test JSONL files follows standard instruction-tuning schema:

```json
{
  "input": "What is one popular dish from Nigeria?",
  "output": "This dish captures the authentic flavor and spirit of Nigeria in Western Africa. Egusi soup — Nigerian Egusi soup is a hearty and savory dish that showcases the unique flavors of West Africa."
}
```

## How to Run

1. Open `01_data_generation.ipynb` in Google Colab and run all cells to generate `africa_galore_qa_food.jsonl` in Google Drive.
2. Open `02_data_preparation.ipynb`, mount Google Drive, and run Activities 1–4 in sequence:
   * **Activity 1**: Load and inspect the raw JSONL dataset.
   * **Activity 2**: Apply HTML, Unicode, whitespace, truncation, and country-mismatch cleaning functions.
   * **Activity 3**: Perform a reproducible 80/20 train/test split (`random_state=42`).
   * **Activity 4**: Transform rows into `{"input", "output"}` records and export to JSONL.

## Dataset Attribution

* Source data: [Africa Galore Dataset](https://storage.googleapis.com/dm-educational/assets/ai_foundations/africa_galore_large.json)
* Regional taxonomy: [United Nations M49 Standard](https://unstats.un.org/unsd/methodology/m49/)
