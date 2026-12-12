# Can a Harness Help Small Open LLMs Pass ETH Biology Exams?

Code for project 11 of the ETH Data Science Lab, Fall 2026: Semeli Ergatoudi and Wesley Remy,
with Arnout Devos (ETH AI Center) as challenge giver and academic coach.

We test how well open-weight LLMs score on real written exams of the ETH Zurich Department of Biology,
graded item by item like a student, and whether a harness (a fixed procedure around the model, without
training) lifts the weaker models. All models run as open models on the Swiss AI serving platform (CSCS).

**Code only.** The exams, answer keys, model answers and grades are not in this repository and will not
be published: a public copy could end up in model training and spoil the benchmark.

## Pipeline

1. **Answer keys** (exams without official solutions): Qwen3.5-397B lists the scored items and writes key A
   (`build_workspace.py`, `draft_answer_key.py`); Kimi K3.1 Pro writes key B, compares the two item by item
   and merges them; on a disagreement Kimi picks a key blind, and Gemma 4 31B breaks the tie
   (`cross_check_keys.py`, `finalize_key.py`, `check_merged_keys.py`, `redo_dropped_items.py`).
2. **Test-takers** answer one exam problem per request from page images, either plain (baseline) or inside a
   harness: prompting, self-revision, parallel, debate, mixture, textbook or Wikipedia retrieval
   (`answer_exam.py`, `harness.py`, `build_corpus_index.py`, `build_wiki_corpus.py`, `make_query_text.py`).
3. **Judge:** Qwen3.8-27B grades every item against the merged key (`judge.py`, `run_batch.py`), using the
   challenge giver's exam-scoring toolkit, which is not part of this repository.
4. **Analysis:** `score_summary.py`, `leaderboard.py`, `judge_agreement.py`, `compare_strategies.py`,
   `make_figures.py`; validation of the judge and of the key pipeline: `validate_judge.py`, `validate_keys.py`.

## Setup

Python 3.11+. Install with `python scripts/setup_env.py` (or `pip install -r requirements.txt`). Put the
challenge giver's scoring toolkit in `toolkit/`, copy `.env.example` to `.env` and add a Swiss AI API key.
On Windows, `compat/windows/` provides the `fcntl` shim the toolkit needs. Exams go in `data/` (git-ignored).

## License

MIT, see [LICENSE](LICENSE).
