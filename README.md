# GROUP23_CENG313: Mining Misconceptions in Mathematics

Course project for CENG313 Introduction to Data Science, based on the Kaggle competition
[Eedi - Mining Misconceptions in Mathematics](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics).

**Current Kaggle score (late submission):** private MAP@25 **0.25061**, public MAP@25 **0.27353**.

> The notebooks are written in Turkish; this README summarizes both assignments in English.

## Group 23

| Name | Student ID | GitHub | Assignment 1 | Assignment 2 |
|---|---|---|---|---|
| İbrahim BETBAŞI | 23118080058 | [ibiqss](https://github.com/ibiqss) | Data loading, preprocessing, EDA, popularity baseline | Error analysis, query enrichment, hybrid model, conclusion |
| Koray CİHAN | 23118080043 | [KorayCihan](https://github.com/KorayCihan) | Validation and metric, text-based baselines, Kaggle submission | Fine-tuning, model comparison, Kaggle submission |

## Competition

Each multiple-choice math question has one correct answer and three wrong answers (distractors).
The goal is to predict, for each distractor, the misconception that could lead a student to
choose it. For each distractor, the 25 most likely of 2,587 candidate misconceptions are ranked,
and the ranking is scored with MAP@25.

## Dataset

The data is provided by the competition and is not included in this repository because of the
Kaggle rules (`data/` is listed in `.gitignore`).

| File | Content |
|---|---|
| `train.csv` | One row per question: question text, subject, construct, four answer texts, the correct answer and a misconception ID for each distractor |
| `test.csv` | Same columns without labels (the public file has only 3 questions) |
| `misconception_mapping.csv` | Candidate list: `MisconceptionId` and `MisconceptionName` |
| `sample_submission.csv` | Expected submission format |

`src/data.py` reshapes the questions into one row per distractor. The models use this table:

| Column | Meaning |
|---|---|
| `QuestionId` | Question ID; also used for grouping in validation |
| `Answer` | Letter of the distractor (A-D) |
| `QueryText` | Question, correct answer and incorrect answer joined into one text |
| `MisconceptionId` | Target label; unlabeled rows are dropped by default |

### Downloading the data

First accept the rules on the Kaggle competition page. Then get the data in one of two ways:

- Click **Download All** in the competition's **Data** tab and extract the CSV files into `data/`.
- Or use the Kaggle API, then extract the downloaded zip file into `data/`:

```bash
kaggle competitions download -c eedi-mining-misconceptions-in-mathematics -p data
```

## Approach

### Assignment 1: EDA and baseline

The notebook follows the seven sections required by the course: problem definition, data overview,
exploratory data analysis, preprocessing, baseline models, Kaggle submission and conclusion.
Every plot is followed by a written interpretation.

| Baseline | Idea |
|---|---|
| Popularity | Predicts the 25 most frequent training misconceptions for every row |
| TF-IDF + cosine | Turns the query and the 2,587 candidate names into TF-IDF vectors and ranks candidates by cosine similarity |
| Sentence embedding + cosine | Encodes the query and candidates with the pretrained `all-MiniLM-L6-v2` model and ranks by cosine similarity (no fine-tuning) |

**Validation:** 20% of the questions are held out, grouped by `QuestionId` (`random_state=42`). Results are also checked with 5-fold `GroupKFold`. The score is MAP@25, reported separately for labels that do (seen) and do not (unseen) appear in the training part.

### Assignment 2: Proposed solution

Notebook: `assignment2_solution.ipynb`. Validation is the same as in Assignment 1 (same holdout
split and 5-fold `GroupKFold`), so the scores can be compared with the baselines.

**1. Error analysis.** We broke down the errors of the embedding baseline:

- The hardest labels are the **most frequent** ones in training. MAP@25 is 0.086 for labels that appear 5 or more times and 0.191 for labels that never appear. The names of the frequent labels are short and generic (e.g. "Rounds down instead of up"), and they occur in 7.4 different constructs on average.
- Scores differ widely between subjects (MAP@25 from 0.017 to 0.330). There is no consistent relationship between query length and score.
- TF-IDF finds 63 rows that the embedding model misses. For 47% of the rows, neither model finds the correct label.

**2. Query enrichment.** `to_long(..., with_context=True)` adds the subject (`SubjectName`) and
construct (`ConstructName`) names to the beginning of the query. The default value keeps the
Assignment 1 behavior.

**3. Hybrid model.** `HybridBaseline` converts the embedding and TF-IDF scores to row-wise z-scores
and takes their weighted sum: `alpha · embedding + (1 − alpha) · TF-IDF`. `alpha=0.9` was chosen
on an inner validation split of the training part only; the holdout set was not used for this choice.

**4. Fine-tuning the embedding model.** `src/finetune.py` fine-tunes `BAAI/bge-base-en-v1.5` on the
`with_context=True` queries with `MultipleNegativesRankingLoss` (5 epochs, batch size 32,
learning rate `2e-5`).

## Results

### Assignment 2 scores

| Model | Holdout MAP@25 | Seen / unseen | 5-fold mean ± std | Kaggle (public / private) |
|---|---|---|---|---|
| Sentence embedding (Assignment 1) | 0.154 | 0.141 / 0.191 | 0.151 ± 0.007 | 0.13422 / 0.14806 |
| Embedding + context | 0.173 | 0.164 / 0.197 | 0.173 ± 0.008 | not submitted |
| Hybrid (alpha=0.9) + context | 0.196 | 0.196 / 0.195 | 0.192 ± 0.013 | not submitted |
| **Fine-tuned `bge-base-en-v1.5` + context** | **0.309** | 0.304 / 0.324 | **0.301 ± 0.017** | **0.27353 / 0.25061** |

- Without any training, query enrichment and the hybrid model raised the best Assignment 1 holdout score from 0.154 to 0.196.
- Fine-tuning gave the largest gain. Hit@25 reached 80.4% on the holdout set and 80.7% on average over 5 folds. The 5-fold mean for unseen labels is 0.302.
- The private Kaggle score rose from 0.14806 to 0.25061 (about 69%). Unlike in Assignment 1, it is clearly below the 5-fold mean (0.301). Possible reasons are discussed in section 8 of the notebook.
- The 5-fold values were recomputed in the Assignment 2 notebook. The mean of the embedding baseline matches Assignment 1, but its standard deviation differs (0.007 instead of 0.011) because the folds were split differently in a different environment.

![Assignment 2 Kaggle late submission score](submissions/assignment2_late_submission.png)

### Assignment 1 baseline scores

| Model | Holdout MAP@25 | Seen / unseen | 5-fold mean ± std | Kaggle (public / private) |
|---|---|---|---|---|
| Popularity | 0.033 | 0.044 / 0.000 | 0.028 ± 0.004 | not submitted |
| TF-IDF + cosine | 0.103 | 0.095 / 0.123 | 0.108 ± 0.006 | not submitted |
| **Sentence embedding + cosine** | **0.154** | 0.141 / 0.191 | **0.151 ± 0.011** | 0.13422 / **0.14806** |

Holdout set: 374 questions, 867 distractors; the labels of 224 of them (25.8%) never appear in the training part.

- The sentence embedding is the best baseline: about 4.7 times the popularity score and 1.5 times the TF-IDF score.
- The popularity baseline cannot find any unseen misconception. The text models can, because they rank the full candidate list.
- The embedding model puts the correct label in the top 25 for 45.9% of the rows, but usually at a low rank.
- The private Kaggle score (0.148) is very close to the holdout score (0.154) and the 5-fold mean (0.151).

![Assignment 1 Kaggle late submission score](submissions/assignment1_late_submission.png)

### EDA findings

| Finding | Value |
|---|---|
| Questions / distractors | 1,869 / 5,607 |
| Labeled distractors | 4,370 (77.9%) |
| Candidate misconceptions | 2,587 |
| Candidates that never appear in training | 983 (38.0%) |
| Candidates that appear only once | 747 |
| Label share of the 25 most frequent misconceptions | 13.6% |
| Held-out labels missing from the remaining training data | 26.2% on average |
| Questions with LaTeX / images | 79.5% / 33.8% |
| Mean word overlap, true and shuffled pairs | 0.081 and 0.039 |

The labels are long-tailed, and many candidates never appear in training. The task is therefore
better treated as matching a query text to a misconception text than as ordinary classification.
Images are available only as alt text, so some distractors cannot be told apart from the text.

## How to run

### Google Colab

1. Accept the competition rules on Kaggle.
2. Add `KAGGLE_USERNAME` and `KAGGLE_KEY` to the **Secrets** panel in Colab.
3. For `assignment2_solution.ipynb`, select a GPU under **Runtime → Change runtime type** (needed for the fine-tuning in section 4).
4. Open `assignment1_eda_baseline.ipynb` or `assignment2_solution.ipynb` in Colab and run all cells. The notebook clones the repository, installs the packages and downloads the data.

### Local

```bash
git clone https://github.com/ceng313-2026/GROUP23_CENG313.git
cd GROUP23_CENG313
pip install -r requirements.txt jupyter
```

Put the data in `data/`, then open either notebook and run all cells:

```bash
jupyter notebook assignment2_solution.ipynb
```

If `pip` or `jupyter` is not found on Windows, use `python -m pip ...` and `python -m notebook ...`.
The embedding models are downloaded from Hugging Face on the first run, so an internet connection is
needed. A GPU is recommended for section 4 of `assignment2_solution.ipynb`.

## Repository structure

```text
GROUP23_CENG313/
├── README.md
├── requirements.txt
├── .gitignore
├── assignment1_eda_baseline.ipynb   Assignment 1: EDA and baseline
├── assignment2_solution.ipynb       Assignment 2: error analysis, query enrichment, hybrid model, fine-tuning
├── src/
│   ├── __init__.py
│   ├── data.py                      Data loading and preprocessing
│   ├── models.py                    Popularity, TF-IDF, sentence embedding and hybrid models
│   ├── finetune.py                  Fine-tuning of the sentence embedding model
│   └── utils.py                     Data checks, plots, error analysis, MAP@25, validation splits, submission
├── data/                            Not committed
└── submissions/                     Kaggle score screenshots
```

## Progress log

| Date | Member | Work |
|---|---|---|
| 2026-11-09 | İbrahim BETBAŞI | Data loading, preprocessing, EDA and popularity baseline |
| 2026-11-12 | İbrahim BETBAŞI | Notebook reorganized into the seven required sections; interpretation added after every plot |
| 2026-11-12 | Koray CİHAN | MAP@25 metric, validation grouped by `QuestionId` and submission writer (`src/utils.py`) |
| 2026-11-12 | Koray CİHAN | TF-IDF and sentence embedding baselines (`src/models.py`); model comparison, seen/unseen scores, 5-fold validation and sample predictions in notebook section 5.2 |
| 2026-11-12 | Koray CİHAN | Kaggle late submission (private 0.14806); scores added to the README and notebook section 6 |
| 2026-12-16 | Koray CİHAN | Fine-tuning module for the sentence embedding model (`src/finetune.py`) |
| 2026-12-16 | İbrahim BETBAŞI | Assignment 2 notebook sections 0-3: error analysis, `with_context` query enrichment, `HybridBaseline` and ablation (holdout + 5-fold) |
| 2026-12-22 | Koray CİHAN | Assignment 2 notebook sections 4-8 (with holdout and 5-fold outputs), Kaggle late submission (private 0.25061), screenshot and README update |
| 2026-12-22 | İbrahim BETBAŞI | Assignment 2 notebook section 8 (conclusion, validation-Kaggle gap, limitations) and Hit@25 values in the section 6 table |
| 2026-12-30 | İbrahim BETBAŞI | README rewritten in English |

## Kaggle submission history

| Date | Member | Model | Public score | Private score | Note |
|---|---|---|---|---|---|
| 2026-11-12 | Koray CİHAN | Sentence embedding + cosine (`all-MiniLM-L6-v2`) | 0.13422 | 0.14806 | Late submission; offline Kaggle notebook, `src/` and model weights added as Kaggle datasets |
| 2026-12-16 | Koray CİHAN | Fine-tuned `BAAI/bge-base-en-v1.5` + context | 0.27353 | 0.25061 | Late submission; model fine-tuned for 5 epochs on all training data, weights added as a Kaggle dataset |
