[titanic_hybrid_stacking_readme.md](https://github.com/user-attachments/files/36203926/titanic_hybrid_stacking_readme.md)
# Titanic-ML-prediction# Titanic: Bayesian-Tree Hybrid Stacking Project

**Combining Hierarchical Bayesian Multilevel Modeling (PyMC) with Gini-Based Random Forests**

This project presents a predictive modeling pipeline for the Kaggle **Titanic: Machine Learning from Disaster** dataset by ensembling two complementary statistical and machine learning paradigms:

1. **Hierarchical Bayesian Multilevel Modeling (`PyMC`):** Performs partial pooling across 12 demographic-by-class cells (`man`, `woman`, `boy`, `girl` $\times$ `1st`, `2nd`, `3rd` class) and models correlated shared-ticket party/family random effects via an `LKJCholeskyCov` prior.
2. **Gini-Indexed Random Forest (`scikit-learn`):** Captures non-linear interactions across high-dimensional tabular features—including cabin decks (`A`–`G`, `U`), grouped social/professional titles, family size, and per-person fare rates (`fpp`).
3. **Bayesian-Tree Hybrid Stacking:** Optimally blends out-of-fold (OOF) posterior survival probabilities with Gini Random Forest probability estimates to improve both classification accuracy and calibration.

---

## Model Performance (5-Fold Stratified Cross-Validation)

Evaluated across 5 stratified folds ($N = 891$ training passengers) without data leakage:

| Model / Ensemble | OOF Accuracy | OOF Log Loss | Optimal Blend Weight |
| :--- | :---: | :---: | :---: |
| **Gini Random Forest** (`max_depth=6`) | `0.8339` (83.39%) | — | `0.32` |
| **Hierarchical Bayesian Model (PyMC M3)** | `0.8406` (84.06%) | — | `0.68` |
| **Hybrid Stacked Ensemble** | **`0.8462` (84.62%)** | **`0.3841`** | `1.00` |

---

## Methodology & Pipeline Architecture

### 1. Dual-Paradigm Feature Engineering
* **Bayesian Structural Features:** Extracts passenger roles (`man`, `woman`, `boy`, `girl`), passenger class indices, shared-ticket party IDs (`tcount >= 2`), and adult-male indicators to separate intra-party survival dynamics.
* **Tree-Based Tabular Features:** Engineers 25 one-hot encoded and numerical predictors, including extracted cabin deck letters, consolidated rare titles (`Capt`, `Col`, `Dr`, `Rev`, `Lady`, etc.), family size (`SibSp + Parch + 1`), median-imputed age/fare, and ticket-adjusted per-person fare (`fpp`).

### 2. Hierarchical Bayesian Model (`PyMC`)
* **Partially Pooled Intercepts:** Models log-odds across the $4 \times 3 = 12$ passenger-type $\times$ class cells with hierarchical shrinkage ($\sigma_{\text{cell}} \sim \text{HalfNormal}(1)$).
* **Correlated Party Effects:** Uses a $2 \times 2$ LKJ Cholesky covariance prior ($\eta = 2.0$) to capture joint survival correlations between adult men and women/children traveling on the same ticket, sampling posterior predictive draws for unseen validation/test parties.

### 3. Out-of-Fold Stacking & Inference
* Fits both models across 5 stratified folds using NUTS sampling (`target_accept=0.95`) for PyMC and 300 Gini trees for the Random Forest.
* Tunes the convex combination weight $w \in [0, 1]$ via grid search ($w_{\text{Bayes}} = 0.68$, $w_{\text{RF}} = 0.32$), then retrains on the full training set to export `titanic_hybrid_submission.csv`.

---

## Project Structure

```text
Titanic-Bayesian-Tree-Hybrid/
├── titanic_hybrid_stacking.ipynb   # End-to-end training, CV, and inference notebook
├── titanic_hybrid_submission.csv   # Generated Kaggle test predictions (418 rows)
├── train.csv                       # Training dataset (auto-fetched via kagglehub if absent)
├── test.csv                        # Test dataset (auto-fetched via kagglehub if absent)
└── README.md                       # Project documentation
```

---

## Getting Started

### Prerequisites & Installation
Clone the repository and install the required scientific Python packages:

```bash
git clone https://github.com/jasmineghalyan-beep/Titanic-Bayesian-Tree-Hybrid.git
cd Titanic-Bayesian-Tree-Hybrid
pip install numpy pandas scipy matplotlib scikit-learn pymc arviz kagglehub jupyter
```

### Running the Notebook
1. Launch Jupyter or upload the notebook to **Google Colab**:
   ```bash
   jupyter notebook titanic_hybrid_stacking.ipynb
   ```
2. If `train.csv` and `test.csv` are not present in the working directory, the notebook automatically downloads the Titanic competition dataset via `kagglehub`.
3. Execute all cells sequentially to run 5-fold cross-validation, optimize the stacking weights, and generate `titanic_hybrid_submission.csv`.

---

## License

This project is open-source and available under the [MIT License](https://opensource.org/licenses/MIT).
