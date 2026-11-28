# Predicting Credit Card Fraud (Kaggle Playground S6E11)

My solution to Kaggle's [Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11): rank 300,000 card transactions by how likely each one is to be fraud. The metric is ROC AUC.

**Final private leaderboard: TODO.** Best public score: 0.95152 (CV 0.95084).

Everything here is my own models trained on the competition data. No predictions from other people's notebooks are blended in, and nothing is tuned against the public leaderboard: every decision is made on 5-fold cross-validation.

## The data

700,000 training rows, 24 features (13 numeric, 5 categorical, 6 flags) and 1.67% fraud. The data was **synthesised from a real dataset** of 20,000 transactions ([original, CC0](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)). That shapes everything:

* Almost every numeric value is copied from the original's set of values. A value like `velocity_score == 33.4` behaves like a **category with its own fraud history**, which a threshold split cannot see.
* The generator left **fingerprints in the digits**: fraud rates differ by the cents of an amount, by its first digit and by how many digits it has.
* The target is **close to additive**. Pairwise interactions, which trees find on their own, add nothing measurable.

## Approach

All feature steps run **inside each CV fold** ([`src/fraud/features.py`](src/fraud/features.py)), and every model is scored on the same five folds, so their out-of-fold predictions can be compared and blended fairly ([`src/fraud/cv.py`](src/fraud/cv.py)). Every run is logged in [`reports/experiments.csv`](reports/experiments.csv) and every submission in [`reports/leaderboard.csv`](reports/leaderboard.csv).

### 1. Digit keys + target encoding

Each of the six decimal columns gets seven label-free **digit keys**: cents, integer part, integer part without its last digit, value to one decimal, first digit, first two digits, and number of integer digits. The raw values and all keys are then **target-encoded**, with scikit-learn's cross-fitted `TargetEncoder`, so no training row sees its own label.

### 2. Models

| Model | CV AUC |
|---|---|
| LightGBM, raw features | 0.94680 |
| LightGBM (31 leaves) + integer/cents split + encodings | 0.94923 |
| **Key GLM**: logistic regression on one-hot keys + standardised encoding logits, C = 0.01 | 0.95004 |
| **Shallow LightGBM** (4 leaves) on the encoded keys | 0.95014 |
| **Shallow XGBoost** (depth 2) | 0.95016 |
| **LightGBM boosted from the GLM**: the trees start from the GLM's log-odds | **0.95037** |
| RealMLP / TabM (neural networks, GPU) | 0.9495–0.9499 |

* **A logistic regression is one of the best models.** Each value enters twice: as a one-hot category (rare values pooled) and as its encoded fraud rate. Strong L2 keeps the thousands of one-hot weights near zero unless the data insists.
* **Shallow trees beat deep ones.** With an additive target, deep trees mostly fit noise: on the same features, 4 leaves score 0.95014 and 31 leaves 0.94907.
* **Boosting from the GLM** lets the trees model only what the additive GLM leaves over, and it is the best single model.

### 3. Blend

Predictions are converted to ranks and averaged with weights fitted on out-of-fold predictions ([`src/fraud/blend.py`](src/fraud/blend.py)). Because fitted weights flatter the OOF score, the blend is also scored with weights fitted on four folds and evaluated on the fifth. Equal weights score the same, so the blend is not overfit to its weights.

The final blend is an **equal-weight rank average of 13 models**: the key GLM, the three GLM-boosted models (LightGBM, XGBoost, CatBoost), shallow LightGBM / XGBoost / CatBoost on the keys, LightGBM and CatBoost on the earlier digit features, two TabM and two RealMLP networks. Fitted weights reach 0.95083 when cross-validated, equal weights 0.95084.

### 4. Full-data refit

CV predicts the test set with the average of five fold models, each trained on 80% of the rows. [`src/fraud/refit.py`](src/fraud/refit.py) retrains the nine tree and GLM models on **all 700,000 rows** instead: it reruns fold 0 with early stopping to find the number of trees (each rerun reproduced its logged fold AUC exactly), then trains on every row with 1.2× that many trees. The neural networks pick their best epoch on validation data, so they keep their fold averages. Refit and fold-average test predictions agree closely (Spearman 0.993–0.9997, see [`reports/refits.csv`](reports/refits.csv)).

CV cannot score a full-data model, so the two final submissions differ only in this step:

| Submission | Test predictions | CV AUC | Public AUC |
|---|---|---|---|
| `blend_v6` | 9 models refit on all rows + 4 networks fold-averaged | 0.95084 | 0.95152 |
| `blend_v5` | all 13 models fold-averaged | 0.95084 | 0.95130 |

TODO: private scores.

## What did not work

* **Adding the original 20,000 rows**, or encodings computed on them: no gain.
* **Pairwise interactions** (target-encoded pairs for trees, one-hot pairs for the GLM): neutral to clearly worse.
* **Group "profile" features** (amount vs. the mean of its merchant category, channel, ...): slightly worse.
* **A one-hot-only logistic regression**, without the encoded rates: 0.944 on one fold.
* **Seed bagging** the GLM-boosted models: seeds correlate at 0.9994+, so a 4-seed LightGBM bag scores the same as one seed (0.95037) and swapping bags into the blend changes nothing.
* **Tuning the blend optimiser**: a logistic-regression stacker, Nelder–Mead and equal weights all land within 0.00005.

## What I learned

* **Look at how the data was made before tuning models.** The biggest gains came from noticing that the synthetic values are copied from a small original dataset and carry digit fingerprints, not from model tuning: digit keys and target encoding moved CV from 0.9468 to 0.9500, more than every later step together.
* **Simple models can win on additive targets.** A strongly regularised logistic regression matched the gradient-boosted trees, and trees helped most when they only modelled what the GLM left over.
* **Most ideas are neutral.** Interactions, group profiles, the original rows, seed bagging and blend-optimiser tuning all landed within ±0.0001. Logging every run in one CSV, on the same folds, is what made "neutral" a clear answer instead of a guess.
* **The public leaderboard is a noisy sample.** Decisions were made on 560,000 out-of-fold rows, not on the public share of the test set, and the public score was used only to check that each submission was sane.

## Reproduce

```bash
make setup       # venv + dependencies (Python ≥ 3.11; a CUDA GPU for the neural networks)
make data        # competition data + original dataset via the Kaggle API
make test        # unit tests
make lint        # ruff lint + format check
python -m fraud.run --list          # all registered experiments
python -m fraud.run glm_k glmb_k4   # run experiments (OOF + test predictions to oof/)
python -m fraud.blend glmb_k4 glm_k lgb_k4 --name my_blend
python -m fraud.submit my_blend     # submissions/my_blend.csv
python -m fraud.refit glmb_k4       # refit on all rows -> oof/glmb_k4_full.npz

make final blend                    # the final 13 models, refits and both final submissions
```

## Credits

The digit keys, the key GLM, shallow trees and boosting from a GLM come from public write-ups by other competitors, which I reimplemented in this pipeline:

* Den Pugovkin, [S6E11 | Scale-Aware Digit GLM](https://www.kaggle.com/code/denpugovkin/s6e11-scale-aware-digit-glm)
* DavutKursun, [S6E11 | What Worked & What Didn't](https://www.kaggle.com/code/davutkursun/s6e11-what-worked-what-didn-t-lb-0-9526)
* Евгений Дворкин, [S6E11 | Deep EDA](https://www.kaggle.com/code/evgendvorkin/s6e11-deep-eda-wide-lm-stack-oof-0-952642)

## License

MIT for the code. The competition data belongs to Kaggle and is not included.
