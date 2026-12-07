# AI Cost Optimizer: when is a cheaper LLM good enough?

Applied Machine Learning, Fall 2026, Team Project 5.
Team: Elizabeth Basta, Charitha Sree Sahithi Paliviri, Ananya Ramachandran Kamalakannan, Erik Schmitz, Bhavya Preethika Vatsavayi

**Blog:** https://elliebasta1.substack.com/p/when-is-a-cheaper-llm-good-enough

## What this project does

Companies often send every request to their most expensive LLM, even when a much cheaper model would give an answer users like just as much. We ask: can a router decide, before any answer exists, whether the cheaper of two models is good enough, and how much money would that save?

We use human votes from the LMArena Human Preference 55K dataset. For each pair of models we label a comparison `cheap_ok = 1` when the cheaper model won or tied. We then price every answer from published per-token prices, build features that exist before an answer is generated, train classifiers, and simulate routing on held-out test data.

**Headline result (test split, cutoffs locked on validation):** keeping worse answers to about 10% of prompts, the recommended router (price-aware matchup history) cuts the bill by 34.5% (95% CI 31.6 to 37.3), from $9.90 to $6.48 per 1,000 requests. Random routing at the same limit saves 19.5%. A price-gap-only rule saves 35.3%, which is statistically a tie. Models that read the prompt rank requests better inside a model pair (within-pair AUC 0.516 for Task 4's random forest, 0.571 for the best stack) but did not save more money.

## What is in this repository

All files sit at the top level of the repo:

- **Notebooks** (`.ipynb`): the four notebooks listed below.
- **Figures** (`.png`): the plots used in the blog and slides.
- **Data and result files** (`.csv`, `.json`, `.parquet`, `.jsonl`): the small tables and intermediate files each task saves, plus our cached Jev scores.
- `README.md` and `REUSE_AND_LLM_DISCLOSURE.md`.

## The notebooks, in the order to run them

The notebooks build on each other, so the files are cumulative:

| Notebook | Covers |
|---|---|
| `ML_Project_task_2_added.ipynb` | Tasks 1 and 2 (data, split, prices, routing pairs) |
| `ML_Project_task4_updated.ipynb` | Tasks 1 to 4 (adds features and the four classifiers). This is the final version of Tasks 3 and 4 |
| `ML_Project_task_5.ipynb` | Task 5 (routing simulation) |
| `ML_Project_task_6.ipynb` | Task 6 (neural router and analysis) |

The tasks themselves:


| Task | What it does | Main files it writes |
|---|---|---|
| 1 | Download and clean the Arena data, make one fixed train/validation/test split by prompt (seed 42), find model pairs with at least 100 votes | `arena_clean.parquet`, `candidate_pairs.csv` |
| 2 | Build the price table, count tokens (tiktoken), cost every answer, keep pairs with a real price gap (87 pairs) | `model_prices.csv`, `arena_costs.parquet`, `routing_pairs.csv` |
| 3 | Engineer 81 features that exist before answering, with leakage-safe (out-of-fold) history features | `features_task3.parquet`, `feature_dictionary.csv`, `train_model_stats.csv` |
| 4 | Train logistic regression, decision tree, random forest and Naive Bayes; tune on validation; choose the routing model on validation | `task4_predictions.parquet`, `run_log_task4.json` |
| 5 | Routing simulation: cost versus quality curves, cutoffs locked on validation, bootstrap intervals, Jev benchmark | `task5_cutoffs.json`, `task5_results.csv` |
| 6 | Neural router on Qwen3 embeddings, noise-ceiling analysis, signal ladder, prompt-cluster map | `task6_results.csv`, `task6_router_variants.csv`, `task6_signal_ladder.csv` |

Run the notebooks in order. Each later task reads files the earlier ones saved.

## Data

- **Source:** [lmarena-ai/arena-human-preference-55k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k) on Hugging Face (57,477 comparisons, 64 models). Task 1 downloads it.
- **Prices:** built in Task 2 from the LiteLLM pricing registry, provider pricing pages and Together AI size tiers. The table is saved as `model_prices.csv` with a source and a confidence label for each model.
- **Data and result files:** the small tables and intermediate files each task saves (prices, routing pairs, features, Task 4 predictions, cutoffs, results, run logs), plus our cached Jev scores. Running the notebooks regenerates all of them.
- **Not in this repo (too large for GitHub):** `arena_clean.parquet` (about 98 MB, rebuilt by Task 1 from the Hugging Face data) and the Qwen3 prompt embeddings (about 109 MB, rebuilt by Task 6 on a GPU runtime).

## How to reproduce

1. Open the notebooks in Google Colab. Task 6 needs a GPU runtime (T4 is enough).
2. Mount Google Drive when asked, or let the notebook create a local `data/` folder. All files are saved in one project folder.
3. Run Tasks 1 to 6 in order. Every random choice uses seed 42.
4. **Jev (TypeSafe AI)** is a hosted API and needs your own API key. To avoid that, the notebooks load our cached scores (`jev_scores.parquet`, `jev_cache.jsonl`) when they are present. Without them, the Jev rows are skipped and everything else still runs.

## Notes and limits

- Results are simulated on historical votes, not measured savings in production.
- Arena votes are noisy, and the longer answer wins 61.3% of decided votes, so a cheap model that writes shorter answers can lose votes it doesn't deserve to lose.
- Prices are estimates from published rates; some models use a related model's price (see the `note` column in `model_prices.csv`).

## Reused code and models, and LLM help

See [REUSE_AND_LLM_DISCLOSURE.md](REUSE_AND_LLM_DISCLOSURE.md).
