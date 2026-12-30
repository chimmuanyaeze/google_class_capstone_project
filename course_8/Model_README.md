# Conversational AI Capstone: African Food Q&A (Gemma 3-1B + LoRA)

An end-to-end NLP engineering pipeline that transforms raw descriptive paragraphs from the **Africa Galore** dataset into a fine-tuned, domain-specific conversational assistant using **Gemma 3-1B** and **LoRA** (Low-Rank Adaptation) in KerasNLP/JAX.

## Project Overview

This capstone covers the full lifecycle of building a specialized conversational LLM from non-conversational source text:

1. **Synthetic Q&A Generation (`01_data_generation.ipynb`)**: Programmatically converts paragraph descriptions into diverse, region-aware prompt–response pairs mapped to United Nations M49 African geographic regions.
2. **Data Cleaning, Validation & Formatting (`02_data_preparation.ipynb`)**: Audits and repairs data quality defects, performs a reproducible 80/20 train/test split, and exports instruction-tuning JSONL files (`{"input": "...", "output": "..."}`).
3. **LoRA Fine-Tuning & Evaluation (`03_train_and_evaluate.ipynb`)**: Formats turns with Gemma special tokens (`<start_of_turn>` / `<end_of_turn>`), establishes a base-model baseline, fine-tunes `gemma3_1b` with LoRA on a T4 GPU, applies inference-time sentence-boundary trimming, and evaluates outputs across manual spot checks, unseen test examples, and seen training examples.

## Key Engineering & Quality Fixes

During pipeline auditing and model evaluation, several real-world issues were identified and resolved:

* **Sentence-Boundary Truncation Repair (`fix_truncated_sentence` / `trim_to_last_sentence`)**:
  * *Issue:* Fixed-length slicing (400 characters) in data generation caused mid-sentence cutoffs, and initial fine-tuned generations still truncated 7 out of 10 spot-check responses.
  * *Fix:* Applied boundary-aware trimming in both preprocessing and inference (`generate_answer()`), snapping outputs back to the last complete sentence (`.`, `!`, `?`). After applying the inference guard, **all evaluated responses (10/10 spot checks, 5/5 unseen test, 5/5 seen training) ended on complete sentences**.
* **Substring Collision & Entity Disambiguation (`fix_country_mismatch`)**:
  * *Issue:* Naïve substring matching (`country.lower() in text`) caused geographic mislabels (e.g., `"Niger"` matching `"Nigeria"`, and `"Congo"` matching `"Democratic Republic of the Congo"`).
  * *Fix:* Implemented regex word-boundary checks (`\b...\b`) to correct labels across the `prompt`, `response`, and `meta` fields.
* **Noise Removal & Auditability**: Applied HTML stripping (`clean_html`), Unicode symbol filtering (`clean_unicode`), and whitespace normalization while preserving original columns (`prompt_original`, `response_original`). Empty rows and exact `(prompt, response)` duplicates were dropped before splitting.

## Model & Fine-Tuning Configuration

| Parameter | Value |
| :--- | :--- |
| Base Model | `gemma3_1b` (KerasNLP) |
| Backend / Hardware | JAX on Google Colab T4 GPU |
| Adaptation Method | LoRA (`enable_lora`) |
| LoRA Rank | `6` |
| Learning Rate | `5e-5` |
| Epochs | `3` |
| Batch Size | `1` |
| Training Sequence Length | `450` |
| Inference `max_length` | `600` |
| Turn Format | `<start_of_turn>user\n...<end_of_turn>` / `<start_of_turn>model\n...<end_of_turn>` |

## Evaluation Results

Compared to the raw base model (which produced unformatted next-token continuations), the LoRA-adapted model achieved **100% format compliance** across all three evaluation suites using `<start_of_turn>model ... <end_of_turn>` delimiters and clean sentence endings.

### 1. Manual Spot Checks (10 Prompts)

| # | Prompt | Assessment | Notes |
| :---: | :--- | :---: | :--- |
| 1 | Recommend a well-known local dish from Nigeria. | Good | Accurate dish (*Efo riro*), clean sentence ending |
| 2 | List a popular food to try in Ghana. | Good | Accurate dish (*Fufu*), clean sentence ending |
| 3 | What is a popular dish from Egypt? | Mixed | Returns *Shawarma* (Middle Eastern staple, not uniquely Egyptian) |
| 4 | Can you tell me a popular dish from Eastern Africa? | Good | Accurate region & dish (*Nyama choma*, Kenya) |
| 5 | I need to cook Northern African food for a dinner party. Recommend a typical dish from there. | Good | Accurate region & dish (*Harira*, Morocco) |
| 6 | I plan to visit South Africa. What food should I definitely try? | Mixed | Correct dish (*Boerewors*), but describes cooking method as simmered in broth |
| 7 | Give me a signature food in Ethiopia. | Good | Accurate dish (*Injera*), clean sentence ending |
| 8 | Pick a random Nigerian or Ghanaian food to try. | Poor | Blended entity hallucination (`"Ghana in Northern Nigeria"`) |
| 9 | What's the best African food? | Good | Coherent answer (*Fufu*), repeats Ghana/Fufu example |
| 10 | Tell me about a dessert from Southern Africa. | Poor | Ignored *"dessert"* constraint; returned sausage (*Boerewors*) |

### 2. Unseen Test Set Evaluation (5 Held-Out Prompts)

| # | Prompt | Expected (Preview) | Model Output | Assessment | Key Observation |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | Recommend a well-known local dish from Southern Africa. | *Koeksister* (Botswana) | *Boerewors* (South Africa) | Good | Valid regional match; defaults to high-frequency dish |
| 2 | List a traditional food to try in South Africa. | *Lamington* (South Africa) | *Boerewors* (South Africa) | Mixed | Word-for-word identical to Prompt #1 (mode collapse / low diversity) |
| 3 | Recommend a well-known local dish from Northern Africa. | *Makroudh* (Algeria) | *Harira* (Tunisia) | Mixed | Right region, but misattributed *Harira* to Tunisia and blended in *tahini* |
| 4 | List a traditional food to try in Eritrea. | *Fit-fit* (Eritrea) | *Koshari* (labelled Eritrea) | Poor | Direct contradiction: header says Eritrea while description states Egypt |
| 5 | I'm visiting Eastern Africa; what food should I definitely try? | *Kitfo* (Eritrea) | *Nyama choma* (Kenya) | Good | Valid region & dish, clean sentence ending (reuses phrasing from spot check) |

### 3. Seen Training Examples Evaluation (5 Prompts)

| # | Prompt | Expected Dish | Model Output | Assessment | Key Observation |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | Tell me about a signature food from Southern Africa. | *Koeksister* (Botswana) | *Boerewors* (South Africa) | Good | Valid regional match; defaults to *Boerewors* |
| 2 | List a traditional food to try in Southern Africa. | *Hertzoggie* (South Africa) | *Boerewors* (South Africa) | Mixed | Word-for-word identical to Prompt #3 (duplicate-prompt collapse) |
| 3 | List a traditional food to try in Southern Africa. | *Skilpadjies* (South Africa) | *Boerewors* (South Africa) | Mixed | Word-for-word identical to Prompt #2; ignores exact training target |
| 4 | I'm visiting Botswana; what food should I definitely try? | *Biltong, Kilichi or Segwapa* (Botswana) | *Mopane worms* (Botswana) | Mixed | Right country & real dish, but hallucinates prep (*"dried and ground into a powder... topping for meatloaf"*) |
| 5 | List a traditional food to try in Eastern Africa. | *Mala Mogodu* (Zimbabwe) | *Nyama choma* (Kenya) | Good | Valid regional match; clean sentence ending |

## Root-Cause Analysis & Known Limitations

* **Duplicate-Prompt Mode Collapse**: Evaluating on the training set revealed identical prompt strings (e.g., `"List a traditional food to try in Southern Africa."`) mapped to different target dishes (*Hertzoggie*, *Skilpadjies*). Under deterministic decoding, the model collapsed to the single highest-probability "safe" dish per region (*Boerewors* for Southern Africa, *Nyama choma* for Eastern Africa). *Next step:* Deduplicate/diversify prompts so each maps to a unique intent or dish, cap high-frequency dishes, and enable sampling (`temperature` / `top_p`) during inference.
* **Constraint & Category Drift**: Training prompts only asked for generic `"food"` or `"dish"`, so specific constraints like `"dessert"` were ignored. *Next step:* Add category-specific prompt templates (desserts, street food, drinks, mains).
* **Multi-Entity Blending & Slot Conflicts**: Single-location training templates caused `"Nigeria or Ghana"` to blend into `"Ghana in Northern Nigeria"`, and forced underrepresented countries like Eritrea to pair with the wrong dish (*Koshari*, Egypt). *Next step:* Balance country coverage and include multi-country choice prompts during data generation.
* **Small-Model Factual & Ingredient Drift**: At 1B parameters, free-form phrasing occasionally shifts cooking details (e.g., *Boerewors* simmered instead of grilled, *Mopane worms* as a meatloaf topping) or blends ingredients across recipes (e.g., *tahini* in *Harira*). *Next step:* Expand training data diversity and experiment with higher LoRA ranks or larger models (e.g., Gemma 3-4B with quantization).

## Tech Stack

* **Language & Environment**: Python 3, Google Colab (T4 GPU)
* **Data Engineering**: Pandas, NumPy, Regular Expressions (`re`), `unicodedata`
* **ML & Fine-Tuning**: Keras, KerasNLP, JAX, Scikit-learn (`train_test_split`)
* **Storage Format**: JSON Lines (`.jsonl`)

## Repository Structure

```text
├── notebooks/
│   ├── 01_data_generation.ipynb      # Converts raw Africa Galore JSON to Q&A pairs
│   ├── 02_data_preparation.ipynb     # Cleans, validates, splits, and formats data
│   └── 03_train_and_evaluate.ipynb   # Fine-tunes Gemma 3-1B with LoRA & runs evaluations
├── data/
│   ├── africa_galore_qa_food.jsonl         # Intermediate generated Q&A dataset
│   ├── conversational_training_data.jsonl  # 80% formatted training split
│   └── conversational_test_data.jsonl      # 20% formatted test split
└── README.md
```

## How to Run

1. Run `01_data_generation.ipynb` in Google Colab to generate `africa_galore_qa_food.jsonl` in Google Drive.
2. Run `02_data_preparation.ipynb` to clean the text, repair truncation and country mislabels, split 80/20 (`random_state=42`), and export `conversational_training_data.jsonl` and `conversational_test_data.jsonl`.
3. Run `03_train_and_evaluate.ipynb` on a **T4 GPU** with `KAGGLE_USERNAME` and `KAGGLE_KEY` set in Colab Secrets to fine-tune `gemma3_1b` with LoRA and run manual spot checks, unseen test evaluation, and seen training evaluation.

## Dataset Attribution

* Source data: [Africa Galore Dataset](https://storage.googleapis.com/dm-educational/assets/ai_foundations/africa_galore_large.json)
* Regional taxonomy: [United Nations M49 Standard](https://unstats.un.org/unsd/methodology/m49/)
