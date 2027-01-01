# IntroductionMachineLearningwithpython

**Code Reproduction & Theoretical Deep-Dive** based on *Introduction to Machine Learning with Python: A Guide for Data Scientists* by **Andreas C. Müller & Sarah Guido** (O'Reilly Media).

## Repository Overview

This repository contains complete, self-contained **Google Colab–ready Jupyter Notebooks (`.ipynb`)** reproducing the algorithms, visualizations, and experiments from **all 8 chapters** of *Introduction to Machine Learning with Python*. Every notebook pairs clean, modern `scikit-learn` code with:

- **Structured Theoretical Explanations** (mathematical formulations, intuition, hyperparameter trade-offs, and strengths/weaknesses).
- **Modern Compatibility** (updated for Python 3.10+ / `scikit-learn` 1.4+ with zero broken legacy dependencies—runs directly in Google Colab without extra installs or manual dataset downloads).
- **Chapter Summaries & Key Takeaways** at the end of every notebook.

---

## Contents & Chapter Notebooks

| Chapter | Notebook | Core Topics Covered |
| :---: | :--- | :--- |
| **1** | [`Chapter_01_Introduction.ipynb`](./Chapter_01_Introduction.ipynb) | ML fundamentals, Python scientific stack (`NumPy`, `SciPy`, `pandas`, `matplotlib`, `scikit-learn`), train/test split, exploratory pair plots, Iris species classification with k-NN |
| **2** | [`Chapter_02_Supervised_Learning.ipynb`](./Chapter_02_Supervised_Learning.ipynb) | Overfitting vs. underfitting, k-NN, Linear Models (OLS, Ridge, Lasso, Logistic Regression, LinearSVC, OvR), Naive Bayes, Decision Trees, Random Forests, Gradient Boosting, Kernelized SVMs, Neural Networks (MLP), uncertainty estimates |
| **3** | [`Chapter_03_Unsupervised_Learning_and_Preprocessing.ipynb`](./Chapter_03_Unsupervised_Learning_and_Preprocessing.ipynb) | Feature scaling (`StandardScaler`, `RobustScaler`, `MinMaxScaler`, `Normalizer`), data leakage, PCA, NMF (signal separation), t-SNE, k-Means, Agglomerative Clustering & dendrograms, DBSCAN, clustering metrics (ARI, NMI, Silhouette) |
| **4** | [`Chapter_04_Representing_Data_and_Engineering_Features.ipynb`](./Chapter_04_Representing_Data_and_Engineering_Features.ipynb) | Categorical One-Hot Encoding (`ColumnTransformer`), binning (`KBinsDiscretizer`), interactions & polynomial features, `log1p` transforms, automatic feature selection (`SelectPercentile`, `SelectFromModel`, `RFE`), domain feature engineering for time series |
| **5** | [`Chapter_05_Model_Evaluation_and_Improvement.ipynb`](./Chapter_05_Model_Evaluation_and_Improvement.ipynb) | Cross-Validation (`KFold`, `StratifiedKFold`, `LeaveOneOut`, `ShuffleSplit`, `GroupKFold`), 3-way splits, `GridSearchCV`, Nested CV, imbalanced metrics (Confusion Matrix, Precision, Recall, $F_1$, PR Curve/AP, ROC-AUC), custom scoring |
| **6** | [`Chapter_06_Algorithm_Chains_and_Pipelines.ipynb`](./Chapter_06_Algorithm_Chains_and_Pipelines.ipynb) | Proving data leakage experimentally, `Pipeline` & `make_pipeline`, joint preprocessing + model grid search (`step__param`), `named_steps` inspection, model-selection grids with `'passthrough'` |
| **7** | [`Chapter_07_Working_with_Text_Data.ipynb`](./Chapter_07_Working_with_Text_Data.ipynb) | String data types, Bag-of-Words (`CountVectorizer`), sentiment analysis, `min_df` & stopwords, TF-IDF (`TfidfVectorizer`), $n$-grams, coefficient interpretation, stemming vs. lemmatization, Topic Modeling with LDA |
| **8** | [`Chapter_08_Wrapping_Up.ipynb`](./Chapter_08_Wrapping_Up.ipynb) | Problem framing, Humans in the Loop, production deployment & `joblib` serialization, A/B testing & bandits, building custom `scikit-learn` estimators (`BaseEstimator`, `TransformerMixin`), and next-steps roadmap |

---

## General Summary of Every Chapter

### Chapter 1: Introduction
Introduces *why* machine learning outperforms fragile hand-coded rules on complex data problems and distinguishes **supervised** (classification and regression) from **unsupervised** learning. It demonstrates the core Python data-science libraries (`NumPy`, `SciPy` sparse matrices, `pandas`, `matplotlib`, `scikit-learn`) and walks through an end-to-end Iris flower classification workflow—highlighting data inspection, train/test splitting for generalization, and `scikit-learn`'s uniform `fit`/`predict`/`score` API.

### Chapter 2: Supervised Learning
Provides a comprehensive survey of the core supervised learning families alongside the fundamental **overfitting vs. underfitting (bias–variance)** trade-off. It reproduces and contrasts **k-Nearest Neighbors**, **Linear Models** (OLS, $L_2$ Ridge, $L_1$ Lasso, Logistic Regression, LinearSVC, and multiclass One-vs-Rest), **Naive Bayes**, **Decision Trees** (including their inability to extrapolate in regression), **Ensembles** (Random Forests and Gradient Boosted Trees), **Kernelized SVMs** (RBF kernel, `C`, `gamma`), and **Neural Networks (MLPs)**, concluding with classifier uncertainty estimates (`decision_function` and `predict_proba`).

### Chapter 3: Unsupervised Learning and Preprocessing
Explores learning from unlabeled data $X$ across two pillars: **transformations** and **clustering**. It demonstrates four feature scalers and emphasizes fitting scalers strictly on training data to prevent leakage. Next, it covers **PCA** (variance maximization and image reconstruction), **NMF** (additive parts-based decomposition and blind source separation), and **t-SNE** (nonlinear manifold visualization), followed by **k-Means** (and its geometric failure cases), **Agglomerative Clustering** (with dendrograms), **DBSCAN** (non-convex clusters and noise detection), and clustering evaluation (ARI, NMI, and Silhouette pitfalls).

### Chapter 4: Representing Data and Engineering Features
Demonstrates that data representation often matters more than algorithm choice. It covers **One-Hot Encoding** via `pandas.get_dummies` and `ColumnTransformer`, **discretization/binning**, **interactions and polynomial features** (allowing linear models to fit complex nonlinear functions), and **logarithmic transforms** (`np.log1p`) for skewed count data. It also compares three **automatic feature selection** techniques (Univariate, Model-Based, and RFE) and concludes with a time-series bike-rental case study showing how domain knowledge transforms a failing model into an accurate forecaster.

### Chapter 5: Model Evaluation and Improvement
Moves beyond single train/test accuracy toward rigorous validation and metric selection. It reproduces **Stratified $k$-Fold**, **Leave-One-Out**, **Shuffle-Split**, and **Group $k$-Fold** cross-validation, explains why tuning on the test set leaks information, and implements **`GridSearchCV`** (with 2D heatmaps, conditional parameter grids, and **Nested CV**). For **imbalanced datasets**, it exposes why accuracy misleads and examines Confusion Matrices, **Precision**, **Recall**, **$F_1$-Score**, threshold tuning, **Precision-Recall Curves**, **ROC-AUC**, multiclass averaging, and metric-driven grid search.

### Chapter 6: Algorithm Chains and Pipelines
Addresses how to chain preprocessing and modeling safely using `scikit-learn`'s **`Pipeline`** and **`make_pipeline`**. It opens with a compelling pure-noise experiment demonstrating how feature selection outside cross-validation creates severe **data leakage** (fake $R^2 > 0.9$), then proves how wrapping all steps inside a `Pipeline` eliminates leakage completely. It further shows how to jointly grid-search preprocessing hyperparameters, model hyperparameters, and even competing model families (`SVC` vs. `RandomForestClassifier`) within one unified `GridSearchCV`.

### Chapter 7: Working with Text Data
Covers natural language processing fundamentals with `scikit-learn`. It introduces the **Bag-of-Words** representation (`CountVectorizer` + sparse matrices), filtering rare tokens (`min_df`) and **stopwords**, and rescaling counts via **TF-IDF** (`TfidfVectorizer`) inside pipelines. It demonstrates capturing local phrase context (such as negation) using **$n$-grams**, visualizing the most predictive positive/negative sentiment coefficients, comparing **stemming vs. lemmatization**, and discovering hidden document themes without labels using **Latent Dirichlet Allocation (LDA)**.

### Chapter 8: Wrapping Up
Synthesizes the full machine learning lifecycle from problem framing to production systems. It discusses **Human-in-the-Loop** workflows, model packaging and serialization with **`joblib`**, monitoring distribution drift, and online evaluation via **A/B testing** and **multi-armed bandits**. Practically, it reproduces `scikit-learn`'s custom estimator design pattern (`BaseEstimator` + `TransformerMixin`), verifying a custom `ClippedStandardScaler` inside `Pipeline` and `GridSearchCV`, and outlines next steps toward advanced theory, modern gradient boosting, and deep learning.

---

## How to Run

### Option 1: Google Colab (Recommended)
1. Upload any `.ipynb` file directly to [Google Colab](https://colab.research.google.com/) (**File $\rightarrow$ Upload notebook**), **or** open it directly from GitHub via **File $\rightarrow$ Open notebook $\rightarrow$ GitHub**.
2. Click **Runtime $\rightarrow$ Run all**. Every notebook uses standard pre-installed Colab libraries (`numpy`, `scipy`, `pandas`, `matplotlib`, `scikit-learn`) and executes cleanly end-to-end with zero extra setup.

### Option 2: Local Jupyter Environment
```bash
pip install numpy scipy pandas matplotlib scikit-learn jupyter
jupyter notebook
```

---

## Reference
- Müller, A. C., & Guido, S. (2016). *Introduction to Machine Learning with Python: A Guide for Data Scientists*. O'Reilly Media.
