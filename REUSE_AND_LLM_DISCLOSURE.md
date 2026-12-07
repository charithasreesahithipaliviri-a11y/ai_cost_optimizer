# Reused code, pretrained models and LLM assistance

Team Project 5, AI Cost Optimizer. This file lists what we reused, what came from outside sources, and where an LLM helped. Everything below was checked against the notebooks in this repo and the price table in `model_prices.csv`.

## 1. Data, pretrained models and external services

| Component | What we used it for | Source |
|---|---|---|
| LMArena Human Preference 55K | The 57,477 human votes the whole project is built on. Task 1 downloads it with the Hugging Face `datasets` library | https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k |
| LiteLLM pricing registry | Per-token prices. 55 of the 64 rows in `model_prices.csv` come from it (two of them add Perplexity's $5 per 1,000 requests search fee). 45 open-weight models are priced at Together AI size-tier rates | https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json |
| Other price sources | The remaining rows use legacy or launch prices: Google Gemini 1.0 Pro, Vertex AI chat-bison, OpenAI legacy pricing, and Mistral's launch price for mistral-medium-2312. Falcon-180B has no price and is left out of routing. Every row records its source and a confidence label | `model_prices.csv` |
| Qwen3-Embedding-0.6B | Pretrained text embeddings for the neural router in Task 6. Loaded as-is through `sentence-transformers` in half precision with a 512-token limit, used only to encode prompts, and not fine-tuned. The router trained on top of the embeddings is our own code | https://huggingface.co/Qwen/Qwen3-Embedding-0.6B |
| Jev (TypeSafe AI), `typesafe/jev-1.14` | Hosted zero-shot decision model, benchmarked in Tasks 5 and 6. We pinned this version instead of the `jev-latest` alias and called it through OpenRouter's `decisions` endpoint (`https://openrouter.ai/api/alpha/decisions`). Its training data is not public, so contamination with Arena data is possible. Our answers are cached in `jev_cache.jsonl` and `jev_scores.parquet`, so Jev does not have to be called again. Running it fresh needs an OpenRouter API key, which is entered at run time and is not stored in any file | https://typesafe.ai/blog/introducing-system-one-models-and-jev |

## 2. Libraries (used as published, not modified)

pandas, NumPy, SciPy, scikit-learn (logistic regression, decision tree, random forest, Naive Bayes, TF-IDF, truncated SVD, k-means, metrics), matplotlib, seaborn, Hugging Face `datasets`, tiktoken (`cl100k_base` token counts), PyTorch, `sentence-transformers` and `transformers` (4.51 or newer), and `requests`. The notebooks were run on Google Colab.

## 3. Related work and what is ours

- **RouteLLM** (Ong et al., 2025, *RouteLLM: Learning to Route LLMs with Preference Data*, https://arxiv.org/abs/2406.18665; code at https://github.com/lm-sys/RouteLLM). Our Task 6 neural router follows the matrix-factorisation router design from this paper. It is implemented from scratch in the Task 6 notebook (the `Router` class in PyTorch). No RouteLLM package or repository code is imported anywhere in our notebooks. We differ in two ways: we use an open embedding model (Qwen3) instead of OpenAI's `text-embedding-3-small` so that the work can be reproduced without an API, and we add auxiliary heads that learn from information available only at training time.
- **Our own work:** the cost-aware ranking (expected saving times the odds that the cheap model is good enough), the noise-ceiling analysis, the leakage-safe out-of-fold history features, and cutoffs locked on validation with bootstrap confidence intervals.

## 4. LLM assistance statement

We used an LLM (Claude, by Anthropic) to help with this project. In the final stage it:
- reviewed the notebooks and found that Task 4 had chosen its routing model and threshold on the test split, and wrote the replacement cells that choose them on the validation split and save Task 4's predictions for Task 5;
- helped correct numbers and wording in the notebooks' summary text after we re-ran them;
- wrote the repository `README.md` and this disclosure, and the checks we used to make sure no API keys were in the files.

**[TEAM: add one or two sentences here saying which parts of the original Task 1 to 6 code and analysis were written with LLM help and which the team wrote, and confirm that every number in the blog and slides comes from running our notebooks. The course asks for this to be stated honestly, and only the team knows it.]**

## 5. Where fixes were made

While reviewing the code we found and corrected one methodological issue, and we state it here for transparency. Task 4 originally selected its routing model and threshold using the test split. The final notebook (`ML_Project_task4_updated.ipynb`) selects them on the validation split and evaluates the test split once. Task 5 and Task 6 were re-run so that they use Task 4's saved predictions.
