#!/usr/bin/env python
# coding: utf-8

# # 6.2C LLM-Generated Notebook
# 
# **Task:** URL classification using the PhiUSIIL Phishing URL dataset.
# 
# This notebook presents the initial LLM-generated solution for the selected classification task. It follows a simple machine-learning workflow: loading and inspecting the dataset, preparing the input features, applying basic preprocessing, training three supervised classification models, and comparing their performance on a held-out test set.
# 
# The purpose of this notebook is to provide a clear baseline solution before further human refinement. More advanced validation, tuning, imbalance analysis, and deeper interpretation are completed in the improved notebook.
# 
# Target meaning from the UCI dataset documentation:
# 
# - `label = 0`: phishing URL
# - `label = 1`: legitimate URL

# **Kernel note:** this notebook requires `numpy`, `pandas`, and `scikit-learn`. If the first code cell raises `ModuleNotFoundError`, select the Anaconda Python kernel, or a Python environment where these packages are installed.

# In[1]:


import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42
DATA_PATH = "PhiUSIIL_Phishing_URL_Dataset.csv"


# ## Q1. Define The Classification Task
# 
# ## Q2. Load And Explore The Dataset

# In[2]:


df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
display(df.head())
df.info()


# **Q1 answer:** this is a binary URL classification task. The input variables are engineered URL and webpage features such as URL length, domain length, HTTPS status, URL similarity score, title matching scores, and webpage structure indicators. The output variable is `label`, where `0` means phishing URL and `1` means legitimate URL.

# In[3]:


print("Label distribution")
display(df["label"].value_counts().rename(index={0: "phishing", 1: "legitimate"}))

print(f"\nDuplicate rows: {df.duplicated().sum()}")
print(f"Total missing values (all columns): {int(df.isna().sum().sum())}")

print("\nMissing values per column (top 10, if any):")
display(df.isna().sum().sort_values(ascending=False).head(10))

print("\nObject (string) columns:")
print(df.select_dtypes(include="object").columns.tolist())

# After dropping IDs/text, the model will use 50 numeric columns + TLD.
print("\nPlanned feature layout: 50 numeric engineered features + TLD (categorical).")

# Pearson correlation: linear link between each numeric feature and the label.
num_cols = df.select_dtypes(include=[np.number]).columns.drop("label", errors="ignore")
corr_with_label = (
    df[num_cols.tolist() + ["label"]]
    .corr(numeric_only=True)["label"]
    .drop("label")
    .sort_values(key=lambda s: s.abs(), ascending=False)
)
print("Top absolute correlations with label (numeric features):")
display(corr_with_label.head(12).to_frame("pearson_r"))


# ### Q2a. Missing-value handling
# 
# The dataset has no missing values. Even so, the preprocessing pipeline still includes imputers: median imputation for numeric features and most-frequent imputation for `TLD`. This is a safe baseline approach because it would still work if a future version of the dataset had missing values.

# ## Q2b-Q2d. 80:20 Split, Feature Types, And Encoding
# 
# The baseline keeps preprocessing simple. It removes `FILENAME`, `URL`, `Domain`, and `Title` because they are high-cardinality identifier/text fields. Keeping them in a basic one-hot encoded model would create a very large sparse matrix and could overfit memorised URLs rather than learn general phishing patterns.
# 
# The baseline keeps `TLD` as the only categorical feature and uses the engineered numeric URL/webpage features.

# In[4]:


y = df["label"]

drop_cols = ["label", "FILENAME", "URL", "Domain", "Title"]
X = df.drop(columns=drop_cols)

categorical_features = ["TLD"]
numeric_features = [c for c in X.columns if c not in categorical_features]

print("Number of numeric features:", len(numeric_features))
print("Categorical features:", categorical_features)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)


# ### Q2b. 80:20 train/test split
# 
# The dataset is split into 80% training data and 20% test data using stratification. Stratification keeps the phishing/legitimate class proportions similar in both sets.

# In[5]:


# Q2c: Show feature types based on the training and test data.
continuous_numeric_features = [
    c for c in numeric_features
    if X_train[c].dtype.kind in "fc" and X_train[c].nunique() > 10
]
discrete_numeric_features = [
    c for c in numeric_features
    if c not in continuous_numeric_features
]

train_dtypes = X_train.dtypes.rename("train_dtype")
test_dtypes = X_test.dtypes.rename("test_dtype")

feature_type_table = (
    pd.concat([train_dtypes, test_dtypes], axis=1)
    .assign(
        feature_group=lambda d: np.select(
            [
                d.index.isin(categorical_features),
                d.index.isin(continuous_numeric_features),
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

print("Categorical features:")
print(categorical_features)

print("\nContinuous numeric features:")
print(continuous_numeric_features)

print("\nDiscrete / binary numeric features:")
print(discrete_numeric_features)

print("\nTraining label proportions:")
display(y_train.value_counts(normalize=True).rename(index={0: "phishing", 1: "legitimate"}))

print("\nTest label proportions:")
display(y_test.value_counts(normalize=True).rename(index={0: "phishing", 1: "legitimate"}))


# ### Q2d-Q2e. Categorical Encoding And Feature-Label Correlation
# 
# `TLD` is the only categorical feature, so it is encoded with `OneHotEncoder(handle_unknown="ignore")`. Numeric features are kept as numeric inputs and scaled for the Logistic Regression model.
# 
# The correlation table above answers Q2e. Features with correlations close to 1 or -1 have strong linear association with the label, while values close to 0 are weakly correlated. In this dataset, `URLSimilarityIndex`, `HasSocialNet`, `HasCopyrightInfo`, `HasDescription`, and `IsHTTPS` are strongly correlated with the label.

# In[6]:


preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_features),
    ]
)


# ## Q3. Create Three Supervised ML Models

# In[7]:


models = {
    "Logistic Regression": LogisticRegression(max_iter=500, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=80,
        max_depth=16,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}

baseline_results = []
fitted_models = {}

for name, model in models.items():
    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("model", model),
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    fitted_models[name] = pipe
    baseline_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Precision_phishing": precision_score(y_test, preds, pos_label=0),
        "Recall_phishing": recall_score(y_test, preds, pos_label=0),
        "F1_phishing": f1_score(y_test, preds, pos_label=0),
    })

results_df = pd.DataFrame(baseline_results).sort_values("F1_phishing", ascending=False)
display(results_df)


# ### Q3a-Q3c. Validation, model decisions, and hyperparameters
# 
# This LLM-generated baseline uses a simple hold-out validation method: models are trained on the 80% training set and evaluated on the 20% test set. The main reported metrics are accuracy, precision, recall, and F1 for the phishing class.
# 
# The three model choices are:
# 
# - **Logistic Regression:** a simple linear baseline after scaling.
# - **Decision Tree:** an interpretable non-linear model.
# - **Random Forest:** an ensemble model that is usually more stable than a single tree.
# 
# The baseline does not run a formal hyperparameter search. Some manual settings are used, such as `max_depth` for tree models and `n_estimators` for Random Forest, mainly to keep the model simple and runtime reasonable. The refined notebook performs the stronger hyperparameter tuning step.

# In[8]:


# Q3d: Simple baseline imbalance comparison using class_weight where supported.
balanced_models = {
    "Logistic Regression balanced": LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),
    "Decision Tree balanced": DecisionTreeClassifier(
        max_depth=12,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),
    "Random Forest balanced": RandomForestClassifier(
        n_estimators=80,
        max_depth=16,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}

balanced_results = []

for name, model in balanced_models.items():
    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("model", model),
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    balanced_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Precision_phishing": precision_score(y_test, preds, pos_label=0),
        "Recall_phishing": recall_score(y_test, preds, pos_label=0),
        "F1_phishing": f1_score(y_test, preds, pos_label=0),
    })

balanced_results_df = pd.DataFrame(balanced_results).sort_values("F1_phishing", ascending=False)
display(balanced_results_df)


# ### Q3d answer. Imbalance handling
# 
# The dataset is mildly imbalanced, with more legitimate URLs than phishing URLs. This baseline checks class weighting for all three models. If the balanced models improve phishing recall or phishing F1, that would suggest the imbalance correction is useful. If the results stay similar, it means the original models already handle both classes well.

# ## Q4. Test-Set Prediction And Model Performance

# In[9]:


for name, pipe in fitted_models.items():
    preds = pipe.predict(X_test)
    print("\n" + "=" * 80)
    print(name)
    print("Confusion matrix [rows=true, columns=predicted], labels=[phishing(0), legitimate(1)]")
    print(confusion_matrix(y_test, preds, labels=[0, 1]))
    print(classification_report(
        y_test,
        preds,
        target_names=["phishing", "legitimate"],
        digits=4,
    ))


# ## Q3e. Model Recommendation
# 
# The baseline recommendation is based mainly on phishing-class F1 and the confusion matrices. If multiple models are effectively tied, Random Forest is a sensible baseline choice because it captures non-linear patterns and is more stable than a single decision tree.
# 
# This notebook is still intentionally simple compared with the refined notebook. It uses a hold-out test split, manual hyperparameter choices, and a basic class-weight comparison rather than a full cross-validation and tuning workflow.

# ## Q5. Feature Importance Using Two Approaches
# 
# This baseline uses two simple feature-importance approaches:
# 
# 1. **Correlation with the label**: a statistical method showing which numeric features have the strongest linear relationship with the target.
# 2. **Random Forest model importance**: a model-based method showing which features the fitted Random Forest uses most.
# 
# This is a simpler version of the feature-importance analysis in the refined notebook.

# In[10]:


# Approach 1: Pearson correlation with the label.
correlation_importance = corr_with_label.to_frame("pearson_correlation")
display(correlation_importance.head(12))

# Approach 2: Random Forest feature importance.
rf_model = fitted_models["Random Forest"]
preprocessor_step = rf_model.named_steps["preprocess"]
model_step = rf_model.named_steps["model"]

feature_names = preprocessor_step.get_feature_names_out()
rf_importance = (
    pd.DataFrame({
        "feature": feature_names,
        "importance": model_step.feature_importances_,
    })
    .sort_values("importance", ascending=False)
)

display(rf_importance.head(12))


# ### Q5 interpretation
# 
# The correlation approach gives a statistical reason for feature relevance: features with larger absolute Pearson correlation values have stronger linear association with the label. In this dataset, `URLSimilarityIndex` is the strongest correlated feature, meaning it is highly associated with whether a URL is phishing or legitimate.
# 
# The Random Forest importance gives a model-based view. If the same features appear near the top in both methods, there is stronger evidence that they are genuinely important for prediction. Differences between the two rankings can happen because Random Forest can capture non-linear relationships and interactions, while correlation only measures linear association.
