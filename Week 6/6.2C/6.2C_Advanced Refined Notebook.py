#!/usr/bin/env python
# coding: utf-8

# # 6.2C Advanced Refined Notebook
# 
# **Task:** URL classification using the PhiUSIIL Phishing URL dataset.
# 
# This notebook is my refined version of the URL classification task. I use it to improve on the initial LLM-generated baseline by making the workflow more careful, reproducible, and easier to justify.
# 
# The main changes are methodological rather than cosmetic. I check the data more critically, avoid using raw identifier columns that could encourage memorisation, use stratified validation, tune the models in a controlled way, compare class-weighted training, evaluate the final model only once on the test set, and interpret the features using two different methods.
# 
# The target variable is `label`:
# 
# - `label = 0`: phishing URL
# - `label = 1`: legitimate URL
# 
# Because the task is about phishing detection, I do not rely on accuracy alone. A missed phishing URL is the most serious error, so I pay particular attention to phishing-class recall and F1 score.

# In[1]:


import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

RANDOM_STATE = 42
DATA_PATH = "PhiUSIIL_Phishing_URL_Dataset.csv"
TEST_SIZE = 0.20
CV_SPLITS = 5
CV_SAMPLE_SIZE = 50000
PERMUTATION_SAMPLE_SIZE = 8000

pd.set_option("display.max_columns", 120)
pd.set_option("display.float_format", lambda x: f"{x:0.4f}")
sns.set_theme(style="whitegrid")


# ## Q1. Define the Classification Task: Inputs and Output

# In[2]:


df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print("Target column: label")
print("label=0 means phishing URL; label=1 means legitimate URL")
display(df.head())


# **Classification task definition:** each row in the dataset represents one URL with a set of engineered URL and webpage features. The model uses these features to predict whether the URL is phishing (`0`) or legitimate (`1`). In practical terms, this is a security classification task: the model is trying to separate risky URLs from safe ones before a user is exposed to them.

# ## Q2. Load and Explore the Dataset
# 
# ### Q2a. Missing Values and Data Audit

# In[3]:


audit = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "missing": df.isna().sum(),
    "unique_values": df.nunique(),
}).sort_values(["dtype", "unique_values"], ascending=[True, False])

print("Duplicate rows:", df.duplicated().sum())
print("Total missing values:", int(df.isna().sum().sum()))
print("\nLabel counts:")
display(df["label"].value_counts().rename(index={0: "phishing", 1: "legitimate"}))
print("\nLabel proportions:")
display((df["label"].value_counts(normalize=True) * 100).round(2).rename("percentage"))
display(audit)


# In[4]:


fig, ax = plt.subplots(figsize=(6, 4))
df["label"].map({0: "phishing", 1: "legitimate"}).value_counts().plot(kind="bar", ax=ax, color=["#c44e52", "#55a868"])
ax.set_title("Class Distribution")
ax.set_xlabel("Class")
ax.set_ylabel("Count")
plt.xticks(rotation=0)
plt.show()


# ### Q2a. Notes on Missing Values and Data Audit
# 
# The dataset is much cleaner than I would expect from a real-world URL feed. There are no missing values and no duplicated rows, which makes the modelling stage easier. That is helpful for this assignment, but it is also a limitation to keep in mind: a deployed phishing detector would usually receive messy, incomplete, and constantly changing URL data.
# 
# The class balance is reasonably good, with about 57% legitimate URLs and 43% phishing URLs. This is not a severe imbalance, but it is still enough that accuracy should not be the only metric. A model could look decent by leaning toward the larger legitimate class, even if it missed too many phishing URLs. For that reason, I use phishing recall and phishing F1 as the main performance indicators.

# ### Q2b. Train/Test Split and Feature Handling Decisions
# 
# Even though this dataset has no missing values, I still include imputers in the preprocessing pipeline. This keeps the workflow robust if the same code is reused on a slightly different version of the data.
# 
# I removed `FILENAME` because it is metadata rather than a useful predictive feature. I also removed `URL`, `Domain`, and `Title` from the modelling pipeline. These columns contain information, but they are also very high-cardinality text/identifier fields. If I encoded them directly, the model could learn patterns that are too specific to this dataset, or even memorise particular URL/domain strings. That would make the results look stronger than they really are.
# 
# The final feature set is therefore based on engineered numeric and structural features, plus `TLD` as the only categorical feature. This gives a fairer test of whether the model can generalise from URL characteristics rather than remembering individual examples.

# In[5]:


target_col = "label"
metadata_or_high_cardinality_cols = ["FILENAME", "URL", "Domain", "Title"]

y = df[target_col]
X = df.drop(columns=[target_col] + metadata_or_high_cardinality_cols)

categorical_features = ["TLD"]
numeric_features = [c for c in X.columns if c not in categorical_features]

continuous_features = [
    c for c in numeric_features
    if df[c].dtype.kind in "fc" and df[c].nunique() > 10
]
discrete_numeric_features = [
    c for c in numeric_features
    if c not in continuous_features
]


# In[6]:


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("Training rows:", X_train.shape[0])
print("Test rows:", X_test.shape[0])
print("\nTraining label proportions:")
display(y_train.value_counts(normalize=True).rename(index={0: "phishing", 1: "legitimate"}))
print("\nTest label proportions:")
display(y_test.value_counts(normalize=True).rename(index={0: "phishing", 1: "legitimate"}))


# ### Q2c. Feature Types Based on Training and Test Data
# 
# The assignment asks for the feature types based on the training and test data. The next cell checks the feature groups after the 80:20 split, so the output is tied directly to `X_train` and `X_test`.
# 
# ### Q2d. Categorical Feature Encoding
# 
# In this modelling setup, `TLD` is the only categorical input feature. It is encoded in the preprocessing pipeline: one-hot encoding is used for Logistic Regression, while ordinal encoding is used for the tree-based models because Random Forest and HistGradientBoosting can work with integer-coded category values.

# In[7]:


# Q2c: Show feature types based on the training and test sets.
train_dtypes = X_train.dtypes.rename("train_dtype")
test_dtypes = X_test.dtypes.rename("test_dtype")

feature_type_table = (
    pd.concat([train_dtypes, test_dtypes], axis=1)
    .assign(
        feature_group=lambda d: np.select(
            [
                d.index.isin(categorical_features),
                d.index.isin(continuous_features),
                d.index.isin(discrete_numeric_features),
            ],
            [
                "categorical",
                "continuous numeric",
                "discrete / binary numeric",
            ],
            default="other",
        )
    )
)

display(feature_type_table)

print("Categorical features requiring encoding:")
print(categorical_features)

print("\nContinuous numeric features:")
print(continuous_features)

print("\nDiscrete / binary numeric features:")
print(discrete_numeric_features)

print("\nQ2d encoding summary:")
print("- Logistic Regression pipeline: TLD -> OneHotEncoder(handle_unknown='ignore')")
print("- Tree-model pipeline: TLD -> OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)")


# **Explanation:** after the train/test split, the feature types are consistent across `X_train` and `X_test`. `TLD` is categorical. The remaining inputs are numeric engineered features, separated into continuous score/ratio features and discrete or binary count/indicator features.
# 
# Categorical encoding is handled inside the preprocessing pipelines. Logistic Regression uses one-hot encoding because it is a linear model and should not treat categories as ordered numbers. Random Forest and HistGradientBoosting use ordinal encoding for `TLD`, which is efficient for tree-based models and handles unseen categories safely with `unknown_value=-1`.

# In[8]:


# Correlation is meaningful for numeric features. Positive values indicate association
# with legitimate URLs; negative values indicate association with phishing URLs.
corr_with_label = (
    df[numeric_features + [target_col]]
    .corr(numeric_only=True)[target_col]
    .drop(target_col)
    .sort_values(key=lambda s: s.abs(), ascending=False)
)

print("Top absolute correlations with label:")
display(corr_with_label.head(15).to_frame("pearson_correlation_with_label"))

fig, ax = plt.subplots(figsize=(8, 6))
corr_with_label.head(15).sort_values().plot(kind="barh", ax=ax, color="#4c72b0")
ax.set_title("Top Numeric Feature Correlations With Label")
ax.set_xlabel("Pearson correlation with label")
plt.show()


# ### Q2e. Correlation Between Features and the Label
# 
# The correlation table gives an early clue about why this dataset is so separable. `URLSimilarityIndex` is by far the strongest single feature, and several webpage legitimacy indicators such as `HasSocialNet`, `HasCopyrightInfo`, and `HasDescription` are also highly correlated with the target.
# 
# This mostly matches intuition. Legitimate websites are more likely to have a complete page structure, copyright information, social links, descriptions, and HTTPS. Phishing pages are often more minimal or hastily assembled. However, these relationships should not be treated as permanent security rules. For example, HTTPS is associated with legitimate URLs here, but many phishing websites now use HTTPS too.
# 
# The most important feature to be cautious about is `URLSimilarityIndex`. A correlation of 0.86 is unusually high. This feature compares a URL with known legitimate URLs, so it already contains a lot of prior knowledge. It is valid to use because it is part of the dataset, but it also explains why the models perform so well. The model is not solving the task from raw URL text alone; it is using a very strong engineered signal.

# ## Q3. Build, Validate, Tune, and Compare Three Supervised ML Models
# 
# ### Q3a. Validation Method, Metrics, and Underfitting/Overfitting Check
# 
# The next cell defines stratified 5-fold cross-validation and phishing-focused metrics so the model comparison is based on recall and F1 for the phishing class, not accuracy alone.
# 
# ### Q3b. Model Design Decisions
# 
# The model pipelines compare a linear baseline, a bagged tree ensemble, and a gradient boosting model so that simple and non-linear decision boundaries are both tested.

# In[9]:


phishing_precision = make_scorer(precision_score, pos_label=0, zero_division=0)
phishing_recall = make_scorer(recall_score, pos_label=0, zero_division=0)
phishing_f1 = make_scorer(f1_score, pos_label=0, zero_division=0)

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision_phishing": phishing_precision,
    "recall_phishing": phishing_recall,
    "f1_phishing": phishing_f1,
    "roc_auc": "roc_auc",
}

cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

# A stratified sample keeps validation/tuning practical while preserving the class ratio.
if len(X_train) > CV_SAMPLE_SIZE:
    X_cv, _, y_cv, _ = train_test_split(
        X_train,
        y_train,
        train_size=CV_SAMPLE_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )
else:
    X_cv, y_cv = X_train, y_train

print("Rows used for cross-validation/tuning:", X_cv.shape[0])
display(y_cv.value_counts(normalize=True).rename(index={0: "phishing", 1: "legitimate"}))


# In[10]:


linear_preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_features),
    ],
    sparse_threshold=0.3,
)

tree_preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), numeric_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), categorical_features),
    ],
    verbose_feature_names_out=False,
)

candidate_models = {
    "Logistic Regression": Pipeline([
        ("preprocess", linear_preprocessor),
        ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ]),
    "Random Forest": Pipeline([
        ("preprocess", tree_preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=120,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ]),
    "HistGradientBoosting": Pipeline([
        ("preprocess", tree_preprocessor),
        ("model", HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.08,
            random_state=RANDOM_STATE,
        )),
    ]),
}


# In[11]:


cv_rows = []

for name, pipe in candidate_models.items():
    scores = cross_validate(
        pipe,
        X_cv,
        y_cv,
        scoring=scoring,
        cv=cv,
        return_train_score=True,
        n_jobs=-1,
    )
    row = {"Model": name}
    for metric in scoring:
        row[f"train_{metric}"] = scores[f"train_{metric}"].mean()
        row[f"valid_{metric}"] = scores[f"test_{metric}"].mean()
        row[f"gap_{metric}"] = row[f"train_{metric}"] - row[f"valid_{metric}"]
    cv_rows.append(row)

cv_results = pd.DataFrame(cv_rows).sort_values("valid_f1_phishing", ascending=False)
display(cv_results)


# ### Q3a. Cross-Validation Results and Underfitting/Overfitting Discussion
# 
# The cross-validation results are almost at ceiling for all three models. At first glance this looks ideal, but I think it is important to ask why the task is so easy.
# 
# The main reason appears to be the engineered feature set, especially `URLSimilarityIndex`. Logistic Regression already performs almost perfectly, which tells me that much of the separation between phishing and legitimate URLs is close to linear. Random Forest and HistGradientBoosting still make sense to test because they can capture non-linear interactions, but there is very little room left for them to improve.
# 
# The train-validation gaps are close to zero, so the models do not show obvious underfitting or overfitting in this validation setup. Still, I would not describe the models as universally perfect. The results are excellent for this benchmark split, but a real deployment would need testing on newer URLs, different domains, and adversarial examples.

# ### Q3c. Hyperparameter Optimisation
# 
# I kept the tuning grid deliberately small. The goal was not to search every possible parameter combination, but to check the main modelling choices in a controlled way. Since this is a phishing detection problem, I used phishing-class F1 as the tuning focus instead of plain accuracy.

# In[12]:


search_spaces = {
    "Logistic Regression": (
        candidate_models["Logistic Regression"],
        {
            "model__C": [0.3, 1.0, 3.0],
            "model__class_weight": [None, "balanced"],
        },
    ),
    "Random Forest": (
        candidate_models["Random Forest"],
        {
            "model__max_depth": [16, None],
            "model__min_samples_leaf": [1, 3],
            "model__class_weight": [None, "balanced"],
        },
    ),
    "HistGradientBoosting": (
        candidate_models["HistGradientBoosting"],
        {
            "model__learning_rate": [0.05, 0.10],
            "model__max_iter": [100, 160],
            "model__l2_regularization": [0.0, 0.1],
        },
    ),
}

tuned_models = {}
tuning_rows = []

for name, (pipe, grid) in search_spaces.items():
    search = GridSearchCV(
        estimator=pipe,
        param_grid=grid,
        scoring=phishing_f1,
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_cv, y_cv)
    tuned_models[name] = search.best_estimator_
    tuning_rows.append({
        "Model": name,
        "Best CV F1_phishing": search.best_score_,
        "Best parameters": search.best_params_,
    })

tuning_results = pd.DataFrame(tuning_rows).sort_values("Best CV F1_phishing", ascending=False)
display(tuning_results)


# ### Q3c. Notes on Hyperparameter Tuning
# 
# The tuning results did not change the performance very much. That is actually a useful finding. In many machine learning tasks, careful tuning is needed to get strong results. Here, the models were already near-perfect before tuning, so the feature quality matters more than the exact parameter values.
# 
# Random Forest and HistGradientBoosting ended up with almost identical performance. Because the metric differences are tiny, I would not choose between them based only on the fourth decimal place. I prefer Random Forest for the final recommendation because it is easier to explain and works naturally with feature-importance analysis.

# ### Q3d. Label Imbalance Handling

# In[13]:


imbalance_rows = []

imbalance_models = {
    "Logistic Regression - default": candidate_models["Logistic Regression"],
    "Logistic Regression - balanced": Pipeline([
        ("preprocess", linear_preprocessor),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
    ]),
    "Random Forest - default": candidate_models["Random Forest"],
    "Random Forest - balanced": Pipeline([
        ("preprocess", tree_preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=120,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ]),
}

for name, pipe in imbalance_models.items():
    scores = cross_validate(
        pipe,
        X_cv,
        y_cv,
        scoring={"recall_phishing": phishing_recall, "f1_phishing": phishing_f1, "balanced_accuracy": "balanced_accuracy"},
        cv=cv,
        n_jobs=-1,
    )
    imbalance_rows.append({
        "Model": name,
        "CV recall_phishing": scores["test_recall_phishing"].mean(),
        "CV F1_phishing": scores["test_f1_phishing"].mean(),
        "CV balanced_accuracy": scores["test_balanced_accuracy"].mean(),
    })

imbalance_results = pd.DataFrame(imbalance_rows).sort_values("CV F1_phishing", ascending=False)
display(imbalance_results)


# ### Q3d. Notes on Label Imbalance Handling
# 
# Class weighting did not improve the model in any meaningful way. This makes sense because the class split is only mildly imbalanced and the features already separate the two classes extremely well.
# 
# I still think the imbalance check is worth including. If phishing URLs were a very small minority, the modelling strategy would need to change. In that case, class weighting, resampling, or threshold adjustment would become much more important. For this dataset, the default model already handles phishing URLs well, so extra balancing is not necessary.
# 
# ### Q3e. Model Recommendation Based on Reported Results
# 
# Based on the validation, tuning, and imbalance results, I recommend **Random Forest** as the preferred model. HistGradientBoosting had a tiny numerical advantage in the cross-validation table, but the difference was not practically meaningful because all models were already near-perfect. Random Forest achieved approximately **0.9999 phishing F1**, had almost no train-validation gap, handled the feature set well, and is easier to explain with feature-importance analysis.

# ## Q4. Test-Set Prediction and Model Performance

# In[14]:


def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    fitted = clone(model)
    fitted.fit(X_train, y_train)
    preds = fitted.predict(X_test)

    if hasattr(fitted, "predict_proba"):
        proba_legitimate = fitted.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, proba_legitimate)
    else:
        roc_auc = np.nan

    return fitted, {
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Balanced accuracy": balanced_accuracy_score(y_test, preds),
        "Precision phishing": precision_score(y_test, preds, pos_label=0, zero_division=0),
        "Recall phishing": recall_score(y_test, preds, pos_label=0, zero_division=0),
        "F1 phishing": f1_score(y_test, preds, pos_label=0, zero_division=0),
        "ROC-AUC": roc_auc,
    }, preds

final_rows = []
final_fitted_models = {}
final_predictions = {}

for name, model in tuned_models.items():
    fitted, metrics, preds = evaluate_model(name, model, X_train, y_train, X_test, y_test)
    final_fitted_models[name] = fitted
    final_predictions[name] = preds
    final_rows.append(metrics)

final_results = pd.DataFrame(final_rows).sort_values("F1 phishing", ascending=False)
display(final_results)

# Model selection follows the Q3e recommendation, not the test-set ranking.
# This keeps the test set genuinely held-out: it is used only for the single final evaluation below.
best_model_name = "Random Forest"
best_model = final_fitted_models[best_model_name]
best_preds = final_predictions[best_model_name]

print("Best model (selected from Q3 recommendation):", best_model_name)
print("\nConfusion matrix [rows=true, columns=predicted], labels=[phishing(0), legitimate(1)]")
print(confusion_matrix(y_test, best_preds, labels=[0, 1]))
print("\nClassification report")
print(classification_report(y_test, best_preds, target_names=["phishing", "legitimate"], digits=4))


# In[15]:


# ROC curve for the best model on the test set.
# The curve plots true positive rate against false positive rate at every probability threshold.
# A classifier with no discriminative power follows the diagonal; our model should sit far to the top-left.
fig, ax = plt.subplots(figsize=(6, 5))

for name, fitted in final_fitted_models.items():
    if hasattr(fitted, "predict_proba"):
        proba = fitted.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc_val = roc_auc_score(y_test, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.4f})")

ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random classifier")
ax.set_xlabel("False Positive Rate (legitimate flagged as phishing)")
ax.set_ylabel("True Positive Rate (phishing correctly detected)")
ax.set_title("ROC Curve — Final Tuned Models on Test Set")
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.show()


# ### Notes on final test performance
# 
# The final test result is perfect, which is a strong outcome, but I would interpret it carefully. The test set was kept separate until the end, so the evaluation process itself is sound. The perfect score mainly shows that this dataset's train and test splits are very well separated by the engineered features.
# 
# In a real security setting, I would not stop here. I would want to test the model on URLs from a later time period, new domains, and examples designed to imitate legitimate websites more closely. Phishing behaviour changes quickly, so a model that performs perfectly on a prepared benchmark may still need monitoring and retraining in practice.
# 
# For this assignment, Random Forest is my final recommendation. It has perfect phishing recall on the test set, no false positives in the reported split, and its decision-tree structure is easier to explain than a more opaque model.

# ## Q5. Feature Importance Using Two Approaches and Statistical Reasons

# In[16]:


# Approach 1: permutation importance on a stratified sample of the test set.
if len(X_test) > PERMUTATION_SAMPLE_SIZE:
    X_perm, _, y_perm, _ = train_test_split(
        X_test,
        y_test,
        train_size=PERMUTATION_SAMPLE_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_test,
    )
else:
    X_perm, y_perm = X_test, y_test

perm = permutation_importance(
    best_model,
    X_perm,
    y_perm,
    scoring=phishing_f1,
    n_repeats=5,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

permutation_importance_df = (
    pd.DataFrame({
        "feature": X_perm.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    })
    .sort_values("importance_mean", ascending=False)
)

print("Permutation importance: reduction in phishing F1 when a feature is shuffled")
display(permutation_importance_df.head(15))


# In[17]:


# Approach 2: statistical association with the target using Pearson correlation
# for numeric features. Negative correlation means higher values are associated
# with phishing; positive correlation means higher values are associated with legitimate URLs.
statistical_importance_df = (
    corr_with_label
    .to_frame("pearson_correlation")
    .assign(abs_correlation=lambda d: d["pearson_correlation"].abs())
    .sort_values("abs_correlation", ascending=False)
)

display(statistical_importance_df.head(15))

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

permutation_importance_df.head(12).sort_values("importance_mean").plot(
    x="feature",
    y="importance_mean",
    kind="barh",
    ax=axes[0],
    legend=False,
    color="#dd8452",
)
axes[0].set_title("Permutation Importance")
axes[0].set_xlabel("Mean decrease in phishing F1")

statistical_importance_df.head(12).sort_values("pearson_correlation").plot(
    y="pearson_correlation",
    kind="barh",
    ax=axes[1],
    legend=False,
    color="#4c72b0",
)
axes[1].set_title("Pearson Correlation With Label")
axes[1].set_xlabel("Correlation")

plt.tight_layout()
plt.show()


# ### Notes on feature importance
# 
# The feature-importance results support the story from the correlation analysis. `URLSimilarityIndex` is the dominant feature, and `IsHTTPS` is the next strongest contributor. Seeing these features appear near the top in both permutation importance and correlation gives me more confidence that they are genuinely central to the model's predictions.
# 
# The more interesting result is that some strongly correlated variables, such as `HasSocialNet` and `HasCopyrightInfo`, have low permutation importance. I interpret this as feature redundancy. These variables are clearly associated with legitimate pages, but once the model already has `URLSimilarityIndex` and `IsHTTPS`, they add less new information.
# 
# This is a useful reminder that feature importance is always conditional on the other features in the model. A low permutation score does not mean a feature is useless in every situation. It may simply mean that another feature is already capturing the same signal more directly.
# 
# Statistically, `URLSimilarityIndex` is unusually strong. With r = 0.86, it explains roughly r² = 0.74, or 74%, of the label variation under a simple linear interpretation. That single feature goes a long way toward explaining why even the simpler models perform so well.

# ## Q6. LLM Used and Human Improvements
# 
# **Which LLM was used?**
# 
# I used ChatGPT to generate the initial baseline notebook for this URL classification task.
# 
# **Can the LLM solve the problem automatically without further human coding?**
# 
# No. The LLM produced a working first draft with all the structural elements (data loading, a train/test split, three models, and a basic evaluation), but it could not fully solve the problem without human intervention. The generated code had several methodological gaps:
# 
# - It kept high-cardinality identifier columns (`FILENAME`, `URL`, `Domain`, `Title`) in the feature matrix, which could cause the model to memorise individual examples rather than learn generalisable patterns.
# - It used accuracy as the primary metric, which masks poor phishing recall in the presence of mild class imbalance.
# - It used a single validation split rather than stratified k-fold cross-validation, making the evaluation less reliable.
# - It did not tune any hyperparameters.
# - It did not check or address class imbalance.
# - It did not apply two distinct feature importance methods, nor provide statistical interpretation of the results.
# 
# **What changes and improvements were made?**
# 
# 1. Excluded `FILENAME`, `URL`, `Domain`, and `Title` from the feature set to prevent identifier leakage and memorisation.
# 2. Switched the primary evaluation metric to phishing-class recall and F1 score, since a missed phishing URL is a more serious error than a false alarm.
# 3. Replaced the single validation split with 5-fold stratified cross-validation, reporting both training and validation scores to assess overfitting.
# 4. Added `GridSearchCV` hyperparameter tuning for all three models (regularisation strength for Logistic Regression; tree depth and estimator count for Random Forest; learning rate and leaf count for HistGradientBoosting).
# 5. Added a dedicated class-imbalance experiment comparing baseline pipelines against `class_weight='balanced'` variants.
# 6. Changed Q4 model selection to be based on CV tuning results (not test-set metrics), so the held-out test set is used only once for the final evaluation.
# 7. Added permutation importance (Approach 1) and Pearson correlation (Approach 2) as two distinct feature importance methods, with statistical interpretation of the findings.

# ## Q7. Prompts Used and Number of LLM Calls
# 
# The exact wording of every ChatGPT message was not copied into the notebook at the time, so the list below records the main prompts/actions in reconstructed form. If the original chat history is available, the exact prompt text should replace these summaries.
# 
# Approximate number of major LLM calls: **7**.
# 
# 1. Prompted ChatGPT to create an initial notebook for URL classification using the PhiUSIIL Phishing URL Dataset, including data loading, exploration, an 80:20 train/test split, preprocessing, three supervised models, and initial evaluation metrics.
# 
# 2. Prompted ChatGPT to align the notebook and report structure with the assignment questions from Q1 to Q8.
# 
# 3. Prompted ChatGPT to review the preprocessing choices, especially whether high-cardinality fields such as `FILENAME`, `URL`, `Domain`, and `Title` should be excluded to reduce memorisation risk.
# 
# 4. Prompted ChatGPT to improve the validation setup by using stratified cross-validation and phishing-focused metrics such as phishing recall and phishing F1 instead of relying on accuracy alone.
# 
# 5. Prompted ChatGPT to add compact hyperparameter tuning for Logistic Regression, Random Forest, and HistGradientBoosting using `GridSearchCV`.
# 
# 6. Prompted ChatGPT to check the label imbalance issue and compare default models against class-weighted versions where appropriate.
# 
# 7. Prompted ChatGPT to add two feature-importance approaches, review the final methodology, correct the model-selection explanation, add the Q3e recommendation, and make the notebook headings match the assignment questions.

# ## Q8. Impact of Large Language Models for Machine Learning Applications
# 
# Large language models can make machine learning work faster, especially at the first-draft stage. In this task, ChatGPT helped by producing a workable notebook structure, suggesting scikit-learn syntax, and helping organise the work around the assignment questions.
# 
# **Positive impact:**
# 
# - *Faster setup:* ChatGPT reduced the time needed to write boilerplate code for loading data, splitting the dataset, building pipelines, fitting models, and reporting metrics.
# - *Syntax support:* It helped with pandas, scikit-learn, and plotting syntax, which made it easier to iterate on the notebook.
# - *Concept explanation:* It was useful for clarifying ideas such as phishing-focused recall, class weighting, cross-validation, permutation importance, and correlation-based interpretation.
# - *Review support:* It helped identify improvements to the workflow, such as keeping the test set for final evaluation and making the notebook headings match the assignment questions.
# 
# **Limitations:**
# 
# - *Human judgement is still required:* The analyst must decide which metric matters most, whether the features are appropriate, and how to interpret unusually high performance.
# - *Methodology can be incomplete:* An LLM-generated first draft may contain working code but still miss issues such as weak validation design, unsuitable metrics, or leakage and memorisation risks.
# - *Outputs need verification:* The code, explanations, and reported results still need to be checked against the dataset, the assignment requirements, and sound machine learning practice.
# - *Overconfidence is possible:* Near-perfect results can look convincing, but a human needs to question whether they reflect genuine generalisation or strong engineered features in a prepared benchmark dataset.
# 
# **Overall assessment:**
# 
# Overall, LLMs are valuable assistants for machine learning applications, but they should not be treated as autonomous analysts. They can speed up coding and documentation, but the human user remains responsible for checking the data, choosing suitable metrics, designing a fair evaluation, and explaining what the results do and do not prove. This is especially important for security tasks such as phishing detection, where a high headline score can hide practical risks.
