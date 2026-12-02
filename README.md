# Predicting Credit Card Fraud (Kaggle Playground S6E11)

My solution to Kaggle's [Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11): rank 300,000 card transactions by how likely each one is to be fraud. The metric is ROC AUC.

**Final private leaderboard: 0.94821, rank 1004 of 3,769 (top 27%)**, up from 1216 on the public board. The winning score was 0.95019. Best public score: 0.95178 (CV 0.95111 on within-fold ranks).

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
| RealMLP / TabM on the encodings (neural networks, GPU) | 0.9495–0.9499 |
| **RealMLP on value categories**: every value's integer part and cents as a category with a learned embedding, 2 epochs | 0.95012 |

* **A logistic regression is one of the best models.** Each value enters twice: as a one-hot category (rare values pooled) and as its encoded fraud rate. Strong L2 keeps the thousands of one-hot weights near zero unless the data insists.
* **Shallow trees beat deep ones.** With an additive target, deep trees mostly fit noise: on the same features, 4 leaves score 0.95014 and 31 leaves 0.94907.
* **Boosting from the GLM** lets the trees model only what the additive GLM leaves over, and it is the best single model.
* **The network that adds most is the one that sees the data differently.** RealMLP on the encodings ranks rows much like the trees. Fed the values themselves as categories ([yekenot's recipe](https://www.kaggle.com/code/yekenot/ps-s6-e11-realmlp-pytabkit)), it learns its own vector per value, scores 0.95012 and lifts the blend by +0.00016 on every fold but one, where it is level. A bug of mine first cost it 0.0016: each frame got its own category list, so validation codes pointed at the wrong embeddings ([`tests/test_features.py`](tests/test_features.py) now checks this).

### 3. Blend

Predictions are converted to ranks and averaged with weights fitted on out-of-fold predictions ([`src/fraud/blend.py`](src/fraud/blend.py)). Because fitted weights flatter the OOF score, the blend is also scored with weights fitted on four folds and evaluated on the fifth. Equal weights score the same, so the blend is not overfit to its weights.

The final blend is an **equal-weight rank average of 17 models**: the key GLM, the three GLM-boosted models (LightGBM, XGBoost, CatBoost), shallow LightGBM / XGBoost / CatBoost on the keys, LightGBM and CatBoost on the earlier digit features, two TabM and two RealMLP networks on the encodings, and four seeds of the value-category RealMLP. Equal weights score 0.95100, fitted weights 0.95099 when cross-validated.

### 4. Full-data refit

CV predicts the test set with the average of five fold models, each trained on 80% of the rows. [`src/fraud/refit.py`](src/fraud/refit.py) retrains a model on **all 700,000 rows** instead. For the nine tree and GLM models it reruns fold 0 with early stopping to find the number of trees (each rerun reproduced its logged fold AUC exactly), then trains on every row with 1.2× that many trees. The value-category RealMLP trains a fixed two epochs, so it is simply trained again on every row. The four networks on the encodings pick their best epoch on validation data and keep their fold averages. Refit and fold-average test predictions agree closely (Spearman 0.993–0.9997, see [`reports/refits.csv`](reports/refits.csv)).

CV cannot score a full-data model, so refit and fold-average versions of each blend have the same CV:

| Submission | Models | Test predictions | CV AUC | Public AUC | Private AUC |
|---|---|---|---|---|---|
| `blend_v9_full` | 17 | as v7_full, then the merchant-risk zone (section 5) | 0.95111* | 0.95178 | **0.94821** |
| `blend_v8_full` | 17 | as v7_full, then both zones | 0.95112* | 0.95178 | 0.94814 |
| `blend_v7_full` | 17 | 13 refit on all rows, 4 fold-averaged | 0.95100 | 0.95173 | 0.94815 |
| `blend_v7` | 17 | all fold-averaged | 0.95100 | 0.95153 | 0.94805 |
| `blend_v6` | 13 | 9 refit, 4 fold-averaged | 0.95084 | 0.95152 | 0.94806 |
| `blend_v5` | 13 | all fold-averaged | 0.95084 | 0.95130 | 0.94797 |

On the public share of the test set, the refit added +0.0002 in both pairs; on the private share, +0.0001 in both.

\* Scored on ranks within each fold, where v7_full scores 0.95105.

### 5. Zero-fraud zones

Among the ~11,700 training frauds, none has `merchant_risk_score` below 13.1. Three sit at exactly 13.1. The models rank the 12,736 rows below that edge low, but not lowest, so [`src/fraud/zones.py`](src/fraud/zones.py) moves them below every other row. Each fold's edge comes from the other four folds: it is 13.1 every time, no held-out fold has a fraud below it, and AUC rises on every fold (+0.00005 to +0.00008).

A clean held-out fold is not enough on its own:

* **Most zones like this are luck.** I searched ~50 zones of the same kind (below the lowest fraud, per numeric column and per category value). With edges from four folds, most of them caught a held-out fraud. One such fraud costs up to −0.0004 on its fold, several times what a zone gains.
* **Without a real floor, the next fraud can land below.** With *n* training frauds that meet a zone's condition, a new fraud falls below all of them with probability up to 1/(n+1).
* **So a zone needs outside evidence of a floor.** The merchant-risk zone has it: the original dataset has 0.9% of its frauds below 13.1. A generator that copied it faithfully would have put ~100 of our frauds there, and there are none.
* **A second published zone is left out.** It covers rows with every risk flag clear, `velocity_score` ≤ 4.1 and merchant risk below 34.8. It also held up across folds (+0.000014), but rests on 15 frauds. Its shape was found on all labels, and if it were wrong it would cost ~7× its gain. With it (`blend_v8_full`), the public score is the same.

The two final submissions are `blend_v9_full` and `blend_v7_full`: the best CV with and without the zone, the step with a tail risk.

## Final result

The private leaderboard confirmed the CV-based choices:

* **The submission that counted, `blend_v9_full`, is also my best private score** of all 11 submissions (0.94821).
* **The merchant-risk zone held**: +0.00006 private (v9_full vs v7_full), in line with its +0.00005 to +0.00008 per fold in CV.
* **Leaving out the second zone was right**: with it, `blend_v8_full` scores 0.94814, slightly below v7_full without any zone.
* **The full-data refit held**: +0.0001 private for both v7 and v6.
* **From v4 on, every step that raised CV also raised the private score.** Across the early blends (v1 to v3, 0.94751 to 0.94776), the order on the private board did not follow CV, but the differences were small.
* **The public leaderboard was noisier than CV**: I moved up ~210 places when the private scores were revealed. All private scores are in [`reports/leaderboard.csv`](reports/leaderboard.csv).

The gap to the top (0.95019, top 100 from 0.94954) is 0.0013 to 0.002.

## What did not work

* **Adding the original 20,000 rows**, or encodings computed on them: no gain.
* **Pairwise interactions** (target-encoded pairs for trees, one-hot pairs for the GLM): neutral to clearly worse.
* **Group "profile" features** (amount vs. the mean of its merchant category, channel, ...): slightly worse.
* **A one-hot-only logistic regression**, without the encoded rates: 0.944 on one fold.
* **Seed bagging** the GLM-boosted trees: seeds correlate at 0.9994+, so a 4-seed LightGBM bag scores the same as one seed (0.95037) and swapping bags into the blend changes nothing.
* **Bagging the target encoder** (another seed for its cross-fitting): seeds correlate at 0.998, and the bag of two scores 0.95038 vs 0.95037.
* **CatBoost's own categorical encoding** (raw values and digit keys as `cat_features`, ordered target statistics): 0.9406 on fold 0, far below the same trees on our encodings (0.9490).
* **Digit keys as extra categories** for the value-category RealMLP: 0.94915 vs 0.95012 without them.
* **Other value-category RealMLPs**: 3 epochs instead of 2 (0.94868), or no encoded columns at all (0.94994, rank correlation 0.998 with the original): neither adds to the blend.
* **The value-category network's crosses for the GLM and trees** (merchant × card × 24h count, merchant × age, one-hot in the GLM and target-encoded for the trees): 0.95008 vs 0.95004 for the GLM, 0.95040 vs 0.95037 for the GLM-boosted LightGBM, nothing in the blend (+0.00001). The keys already carry what the crosses add.
* **TabM on value categories**: does not fit in 4 GB of GPU memory.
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
