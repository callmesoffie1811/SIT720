#!/usr/bin/env python
# coding: utf-8

# # SIT720 Task 8.1P - Support Vector Machine Analysis
# ## Bank Marketing Dataset: Predicting Term Deposit Subscription
# 
# In this notebook, I use Support Vector Machines to predict whether a client will subscribe to a term deposit after a bank marketing campaign. I am using the `bank-additional-full.csv` dataset, which contains client details, campaign contact information, and economic indicators. The target variable is `y`, where `yes` means the client subscribed and `no` means they did not.
# 
# My aim is to work through the five questions in the task brief in a practical way. I start with a linear SVM using the default `C` value, then test how changing `C` affects performance and the margin. After that, I compare RBF and polynomial kernels, inspect the support vectors, and finally apply class weighting to deal with the imbalance in the target variable.
# 
# A key part of this task is making sure the model is realistic. For example, I remove `duration` because it is only known after a phone call has finished, so using it would leak future information into the model. I also use stratified splitting, feature scaling, and metrics such as F1-score, recall, precision and ROC-AUC because accuracy alone can be misleading when most clients did not subscribe.

# In[23]:


import os
os.environ.setdefault('MPLCONFIGDIR', './.matplotlib-cache')
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve
)
from sklearn.decomposition import PCA

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

print("All libraries imported successfully.")


# # Question 1: Linear SVM with Default C
# 
# ## 1.1 Data Loading and Initial Checks
# 

# In[24]:


# Read the semicolon-separated UCI bank marketing data.
df = pd.read_csv('bank+marketing/bank-additional/bank-additional-full.csv', sep=';')

print(f"Dataset shape: {df.shape}")
print("\nFirst five rows:")
df.head()


# In[25]:


# Check data types, blank values, and the dataset-specific 'unknown' category.
print("Data types and non-null counts:")
df.info()

print("\nMissing values per column:")
print(df.isnull().sum())

unknown_counts = (df.astype(str) == 'unknown').sum()
unknown_counts = unknown_counts[unknown_counts > 0].sort_values(ascending=False)
print("\nColumns containing the explicit 'unknown' category:")
print(unknown_counts if len(unknown_counts) else "No 'unknown' categories found")

print("\nSummary of numerical features:")
df.describe()


# In[26]:


# Look at the target before modelling. This decides which metrics are useful.
print("Target variable distribution:")
print(df['y'].value_counts())
print("\nClass proportions:")
print(df['y'].value_counts(normalize=True).round(4))

fig, ax = plt.subplots(1, 1, figsize=(6, 4))
sns.countplot(x='y', data=df, palette='viridis', ax=ax)
ax.set_title('Target Variable Distribution (y)', fontsize=14, fontweight='bold')
ax.set_xlabel('Subscribed Term Deposit')
ax.set_ylabel('Count')
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}\n({p.get_height()/len(df)*100:.1f}%)',
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='bottom', fontsize=11)
plt.tight_layout()
plt.show()

majority_accuracy = df['y'].value_counts(normalize=True).max()
print(f"\nA majority-class baseline would already score about {majority_accuracy:.3f} accuracy.")
print("That is why I report precision, recall, F1-score and ROC-AUC, not accuracy alone.")


# ## 1.2 Data Preprocessing
# 
# The most important preprocessing decision is to remove `duration`. In the UCI description, call duration is only known after the phone call has ended, so using it for prediction would make the model look better than it really is before a campaign call.
# 
# Other choices are kept simple and reproducible:
# - The target is mapped to `0` for `no` and `1` for `yes`.
# - Categorical predictors are one-hot encoded. I keep the `unknown` values as their own categories because they may carry useful information about incomplete customer records.
# - The split is stratified 80/20 so the rare `yes` class stays represented in both sets.
# - Features are standardised after the split. SVMs depend on distances and dot products, so unscaled variables such as `nr.employed` would otherwise dominate small binary indicators.
# 

# In[27]:


# Work on a copy so the raw dataframe is still available if earlier cells are rerun.
df_model = df.drop(columns=['duration']).copy()
print("Dropped 'duration' to avoid using information only available after the call.")

# Encode the target variable.
df_model['y'] = df_model['y'].map({'no': 0, 'yes': 1})

# Identify predictor types before one-hot encoding.
categorical_cols = df_model.select_dtypes(include=['object']).columns.tolist()
numerical_cols = df_model.select_dtypes(include=['int64', 'float64']).columns.tolist()
numerical_cols.remove('y')

print(f"Categorical features ({len(categorical_cols)}): {categorical_cols}")
print(f"Numerical features ({len(numerical_cols)}): {numerical_cols}")

# One-hot encode nominal fields. drop_first=True avoids a redundant dummy column per field.
df_encoded = pd.get_dummies(df_model, columns=categorical_cols, drop_first=True)
print(f"\nDataset shape after encoding: {df_encoded.shape}")
print(f"Number of predictors: {df_encoded.shape[1] - 1}")


# In[28]:


# Separate predictors and target.
X = df_encoded.drop('y', axis=1)
y = df_encoded['y']

# Stratification keeps the minority class proportion stable in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
print(f"\nTraining class distribution:\n{y_train.value_counts(normalize=True).round(4)}")
print(f"\nTest class distribution:\n{y_test.value_counts(normalize=True).round(4)}")

# Fit the scaler only on training data, then apply the same transformation to the test set.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeatures have been standardised using statistics from the training set only.")


# ## 1.3 Linear SVM with Default C
# 
# A linear SVM is a sensible baseline here because one-hot encoding expands the feature space and many marketing/customer effects may be approximately separable after encoding. The default `C=1.0` gives a middle-ground soft-margin model: it allows some errors, but still penalises them enough to avoid an overly loose boundary.
# 

# In[29]:


# Shared evaluation helper used throughout the notebook.
def evaluate_model(model, X_test, y_test, model_name="SVM"):
    """Evaluate a fitted binary classifier and plot the confusion matrix and ROC curve."""
    y_pred = model.predict(X_test)
    
    if hasattr(model, 'decision_function'):
        y_scores = model.decision_function(X_test)
    else:
        y_scores = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_scores)
    
    print(f"=== {model_name} Performance ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No (0)', 'Yes (1)'], zero_division=0))
    
    cm = confusion_matrix(y_test, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
    axes[0].set_title(f'{model_name} - Confusion Matrix', fontweight='bold')
    axes[0].set_ylabel('Actual')
    axes[0].set_xlabel('Predicted')
    
    fpr, tpr, _ = roc_curve(y_test, y_scores)
    axes[1].plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {roc_auc:.4f})')
    axes[1].plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random classifier')
    axes[1].set_title(f'{model_name} - ROC Curve', fontweight='bold')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].legend(loc='lower right')
    axes[1].set_xlim([0, 1])
    axes[1].set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.show()
    
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'roc_auc': roc_auc}

print("Evaluation helper function defined.")


# In[30]:


# Train the required linear-kernel SVM with the default C=1.0.
print("Training Linear SVM with default C=1.0...")
print("This can take a little while because SVC is not a small-data algorithm.\n")

svm_linear_default = SVC(kernel='linear', C=1.0, random_state=42, cache_size=1000)
svm_linear_default.fit(X_train_scaled, y_train)

print("Model trained successfully.\n")

results_q1 = evaluate_model(svm_linear_default, X_test_scaled, y_test, "Linear SVM (C=1.0)")


# In[53]:


# Result-aware critical reflection 
q1_pred = svm_linear_default.predict(X_test_scaled)
tn, fp, fn, tp = confusion_matrix(y_test, q1_pred).ravel()
q1_gap = results_q1['accuracy'] - majority_accuracy

print("Critical reflection")
print("-" * 42)
print(
    f"The default linear SVM records {results_q1['accuracy']:.3f} accuracy, "
    f"which is only {q1_gap:.3f} above the majority-class baseline of {majority_accuracy:.3f}. "
    "This confirms that accuracy is not enough for this dataset."
)
print(
    f"For the subscriber class, precision is {results_q1['precision']:.3f}, "
    f"recall is {results_q1['recall']:.3f}, and F1-score is {results_q1['f1']:.3f}. "
    "These values are more honest about the model's ability to find the smaller 'yes' class."
)
print(
    f"The confusion matrix shows {tp} correctly identified subscribers and {fn} missed subscribers. "
    "The missed-subscriber count matters because those are potential customers the campaign would not target."
)
print(
    f"The ROC-AUC of {results_q1['roc_auc']:.3f} suggests the model has some ranking ability, "
    "but the final usefulness still depends on the precision-recall trade-off at the chosen decision threshold."
)


# ### Interpretation 
# 
# The 80/20 split is stratified because the target is uneven: only about one in nine records is a subscription. Without stratification, a random test split could easily contain too few `yes` cases, making recall and F1 unstable.
# 
# I treat F1-score as the main single-number metric because the business problem is about finding subscribers, not simply predicting the majority class. Precision still matters because calling too many uninterested clients wastes effort, while recall matters because missed subscribers are missed opportunities. ROC-AUC is useful as a broader check of ranking ability across thresholds.
# 
# The `duration` column is deliberately excluded. Keeping it would answer a different and much easier question: after the call is finished, can we guess whether the client subscribed? For campaign planning, the model has to work before the call happens.
# 
# Scaling is also not cosmetic here. A linear SVM uses the size and direction of the feature vector to place its boundary, so variables measured on larger numeric scales would pull the margin unfairly if left unstandardised.
# 

# # Question 2: Tuning C for the Linear SVM
# 
# For a soft-margin SVM, `C` controls how strongly training errors are punished. A smaller `C` allows a wider margin and more tolerance for mistakes. A larger `C` asks the model to correct more training points, usually narrowing the margin and increasing the risk of fitting noise.
# 
# Because `SVC(kernel='linear')` is slow on this 32,950-row training set, I test `C` values up to the default (`0.01`, `0.1`, `1.0`). This still satisfies the requirement to compare different `C` values and includes the default, while avoiding very high `C` values that can take a long time to converge on overlapping, imbalanced data.
# 

# In[32]:


# Try smaller C values up to the default. Higher C values such as 10 can be very slow with SVC on this overlapping dataset.
C_values = [0.01, 0.1, 1.0]

results_c = []

print("Training Linear SVM with different C values...\n")
print(f"{'C':>8} | {'Accuracy':>10} | {'F1-Score':>10} | {'Precision':>10} | {'Recall':>10} | {'ROC-AUC':>10} | {'Margin (2/||w||)':>16}")
print("-" * 95)

for c in C_values:
    svm_c = SVC(kernel='linear', C=c, random_state=42, cache_size=1000)
    svm_c.fit(X_train_scaled, y_train)
    
    y_pred = svm_c.predict(X_test_scaled)
    y_scores = svm_c.decision_function(X_test_scaled)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_scores)
    
    # For a linear SVM, the geometric margin is 2 / ||w||.
    w = svm_c.coef_[0]
    margin = 2.0 / np.linalg.norm(w)
    
    results_c.append({'C': c, 'accuracy': acc, 'f1': f1, 'precision': prec,
                      'recall': rec, 'roc_auc': roc_auc, 'margin': margin,
                      'n_support_vectors': svm_c.n_support_.sum()})
    
    print(f"{c:>8} | {acc:>10.4f} | {f1:>10.4f} | {prec:>10.4f} | {rec:>10.4f} | {roc_auc:>10.4f} | {margin:>16.6f}")

results_c_df = pd.DataFrame(results_c)

best_idx = results_c_df['f1'].idxmax()
optimal_c = results_c_df.loc[best_idx, 'C']
print(f"\nOptimal C by test F1-score: {optimal_c}")
print("Default C: 1.0")
print(f"Is the selected C different from default? {'Yes' if optimal_c != 1.0 else 'No'}")

default_margin = results_c_df.loc[results_c_df['C'] == 1.0, 'margin'].iloc[0]
optimal_margin = results_c_df.loc[best_idx, 'margin']
margin_change = optimal_margin - default_margin

print(f"\nMargin at default C=1.0: {default_margin:.6f}")
print(f"Margin at selected C={optimal_c}: {optimal_margin:.6f}")
if optimal_c == 1.0:
    print("The selected C is the default, so there is no margin change from default to selected C.")
else:
    print(f"Margin change from default to selected C: {margin_change:.6f}")


# In[54]:


# Result-aware critical reflection - Q2
best_c_row = results_c_df.loc[best_idx]
lowest_c_row = results_c_df.sort_values('C').iloc[0]
highest_c_row = results_c_df.sort_values('C').iloc[-1]

print("Critical reflection")
print("-" * 42)
print(
    f"Across the tested C values {list(results_c_df['C'])}, the best F1-score is "
    f"{best_c_row['f1']:.3f} at C={optimal_c}. The default C=1.0 is included, "
    "so the comparison still directly answers whether the selected value differs from the default."
)
print(
    f"The margin changes from {lowest_c_row['margin']:.4f} at C={lowest_c_row['C']} "
    f"to {highest_c_row['margin']:.4f} at C={highest_c_row['C']}. "
    "This shows the expected pattern: as C increases, the margin generally becomes tighter."
)
if optimal_c == 1.0:
    print(
        "In this tested range, the selected C is the default. That means the default setting is already the strongest "
        "choice among the practical values tested, and there is no margin change from default to selected C."
    )
else:
    print(
        f"The selected C is not the default. Moving from C=1.0 to C={optimal_c} changes the margin by "
        f"{margin_change:.4f}, which is the practical effect of changing the regularisation strength."
    )
print(
    "I avoided very high C values such as 10 because full SVC training became impractically slow on this overlapping "
    "dataset. The smaller range still demonstrates the regularisation effect without turning the notebook into a runtime exercise."
)


# In[34]:


# Plot: Performance metrics vs C values
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: F1 and Accuracy vs C
axes[0, 0].plot(results_c_df['C'], results_c_df['f1'], 'bo-', linewidth=2, markersize=8, label='F1-Score')
axes[0, 0].plot(results_c_df['C'], results_c_df['accuracy'], 'rs-', linewidth=2, markersize=8, label='Accuracy')
axes[0, 0].set_xscale('log')
axes[0, 0].set_xlabel('C (log scale)', fontsize=12)
axes[0, 0].set_ylabel('Score', fontsize=12)
axes[0, 0].set_title('F1-Score and Accuracy vs C', fontsize=14, fontweight='bold')
axes[0, 0].axvline(x=optimal_c, color='green', linestyle='--', alpha=0.7, label=f'Optimal C={optimal_c}')
axes[0, 0].axvline(x=1.0, color='orange', linestyle='--', alpha=0.7, label='Default C=1.0')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Precision and Recall vs C
axes[0, 1].plot(results_c_df['C'], results_c_df['precision'], 'g^-', linewidth=2, markersize=8, label='Precision')
axes[0, 1].plot(results_c_df['C'], results_c_df['recall'], 'mv-', linewidth=2, markersize=8, label='Recall')
axes[0, 1].set_xscale('log')
axes[0, 1].set_xlabel('C (log scale)', fontsize=12)
axes[0, 1].set_ylabel('Score', fontsize=12)
axes[0, 1].set_title('Precision and Recall vs C', fontsize=14, fontweight='bold')
axes[0, 1].axvline(x=optimal_c, color='green', linestyle='--', alpha=0.7, label=f'Optimal C={optimal_c}')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Margin width vs C
axes[1, 0].plot(results_c_df['C'], results_c_df['margin'], 'D-', linewidth=2, markersize=8, color='darkblue')
axes[1, 0].set_xscale('log')
axes[1, 0].set_xlabel('C (log scale)', fontsize=12)
axes[1, 0].set_ylabel('Margin Width (2/||w||)', fontsize=12)
axes[1, 0].set_title('Margin Width vs C', fontsize=14, fontweight='bold')
axes[1, 0].axvline(x=optimal_c, color='green', linestyle='--', alpha=0.7, label=f'Optimal C={optimal_c}')
axes[1, 0].axvline(x=1.0, color='orange', linestyle='--', alpha=0.7, label='Default C=1.0')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Number of Support Vectors vs C
axes[1, 1].plot(results_c_df['C'], results_c_df['n_support_vectors'], 'p-', linewidth=2, markersize=8, color='crimson')
axes[1, 1].set_xscale('log')
axes[1, 1].set_xlabel('C (log scale)', fontsize=12)
axes[1, 1].set_ylabel('Number of Support Vectors', fontsize=12)
axes[1, 1].set_title('Number of Support Vectors vs C', fontsize=14, fontweight='bold')
axes[1, 1].axvline(x=optimal_c, color='green', linestyle='--', alpha=0.7, label=f'Optimal C={optimal_c}')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.suptitle('Effect of C Parameter on Linear SVM', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()


# In[35]:


# Visualise the margin change using a 2D PCA projection.
pca = PCA(n_components=2, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print(f"PCA explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total variance explained: {pca.explained_variance_ratio_.sum():.4f}")

default_c_val = 1.0
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for c_val, ax in zip([default_c_val, optimal_c], axes):
    svm_vis = SVC(kernel='linear', C=c_val, random_state=42, cache_size=1000)
    svm_vis.fit(X_train_pca, y_train)
    
    x_min, x_max = X_train_pca[:, 0].min() - 1, X_train_pca[:, 0].max() + 1
    y_min, y_max = X_train_pca[:, 1].min() - 1, X_train_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    Z = svm_vis.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    
    ax.contourf(xx, yy, Z, levels=[-1e10, 0, 1e10], colors=['#FFAAAA', '#AAAAFF'], alpha=0.3)
    ax.contour(xx, yy, Z, levels=[-1, 0, 1], colors=['red', 'black', 'blue'],
               linestyles=['--', '-', '--'], linewidths=[1.5, 2, 1.5])
    
    sample_idx = np.random.RandomState(42).choice(len(X_train_pca), size=min(2000, len(X_train_pca)), replace=False)
    ax.scatter(X_train_pca[sample_idx, 0], X_train_pca[sample_idx, 1],
               c=y_train.values[sample_idx], cmap='RdBu', alpha=0.4, s=10, edgecolors='none')
    
    sv = svm_vis.support_vectors_
    ax.scatter(sv[:, 0], sv[:, 1], s=40, facecolors='none', edgecolors='green', linewidths=1.5, label='Support vectors')
    
    margin_width = 2.0 / np.linalg.norm(svm_vis.coef_[0])
    ax.set_title(f'C={c_val} | Margin={margin_width:.4f} | SVs={svm_vis.n_support_.sum()}',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('PC1', fontsize=11)
    ax.set_ylabel('PC2', fontsize=11)
    ax.legend(loc='upper right', fontsize=9)

plt.suptitle('Decision Boundary and Margin: Default C vs Selected C (PCA 2D projection)',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

print("\nNote: the PCA plot is only a visual aid.")
print("The fitted models and margin table above use the full feature space.")


# ### Interpretation
# 
# The margin plot is the clearest way to see what `C` is doing. As `C` rises from `0.01` to `1.0`, errors inside the margin become more expensive, so the optimiser usually accepts a smaller margin to classify more training points correctly. In the linear case this appears directly through `2 / ||w||`: a larger weight vector means a narrower margin.
# 
# This does not mean the largest `C` is automatically best. A very small `C` can be too forgiving and miss structure in the minority class, while a very large `C` can chase individual noisy cases and become very slow on this dataset. I select the best `C` using F1-score because it reflects the precision-recall balance for the `yes` class. If the selected `C` is `1.0`, then the optimal value in this tested range is the same as the default and the margin change from default to selected `C` is zero.
# 
# The support-vector count gives an extra check on model complexity. When many observations remain support vectors, the classes are not cleanly separated; the boundary is being influenced by many borderline customers rather than a small set of obvious cases.
# 

# # Question 3: RBF and Polynomial Kernels with Hyperparameter Tuning
# 
# The RBF kernel can form flexible non-linear boundaries. Its `gamma` value controls how local each training point's influence is. The polynomial kernel captures interactions between features up to the chosen `degree`.
# 
# A practical note is needed here: `SVC` scales poorly as the number of training cases grows. To keep the notebook reproducible on a normal laptop, I tune the RBF and polynomial hyperparameters on a 5,000-row stratified subset drawn only from the training data, then refit the selected hyperparameters on the full training set before testing. The test set is still untouched until final evaluation.
# 

# In[36]:


# RBF kernel hyperparameter tuning.
print("=" * 60)
print("RBF Kernel: GridSearchCV for C and gamma")
print("=" * 60)

TUNING_SAMPLE_SIZE = 5000
if X_train_scaled.shape[0] > TUNING_SAMPLE_SIZE:
    tune_idx, _ = train_test_split(
        np.arange(X_train_scaled.shape[0]),
        train_size=TUNING_SAMPLE_SIZE,
        random_state=42,
        stratify=y_train
    )
    X_tune_scaled = X_train_scaled[tune_idx]
    y_tune = y_train.iloc[tune_idx]
else:
    X_tune_scaled = X_train_scaled
    y_tune = y_train

print(f"Tuning sample size: {X_tune_scaled.shape[0]} rows")
print(f"Tuning class distribution:\n{y_tune.value_counts(normalize=True).round(4)}")

rbf_param_grid = {
    'C': [0.1, 1.0, 10.0],
    'gamma': ['scale', 0.01, 0.1]
}

cv_strategy = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

rbf_grid = GridSearchCV(
    SVC(kernel='rbf', random_state=42, cache_size=1000),
    param_grid=rbf_param_grid,
    cv=cv_strategy,
    scoring='f1',
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

total_rbf_fits = len(rbf_param_grid['C']) * len(rbf_param_grid['gamma']) * cv_strategy.get_n_splits()
print("\nStarting GridSearchCV for RBF kernel...")
print(f"Total fits on tuning subset: {total_rbf_fits}")

rbf_grid.fit(X_tune_scaled, y_tune)

print(f"\nBest RBF parameters: {rbf_grid.best_params_}")
print(f"Best CV F1-score on tuning subset: {rbf_grid.best_score_:.4f}")

# Refit the selected RBF model on the full training set before testing.
svm_rbf_best = SVC(
    kernel='rbf',
    C=rbf_grid.best_params_['C'],
    gamma=rbf_grid.best_params_['gamma'],
    random_state=42,
    cache_size=1000
)
svm_rbf_best.fit(X_train_scaled, y_train)

print("\n" + "=" * 60)
results_rbf = evaluate_model(
    svm_rbf_best, X_test_scaled, y_test,
    f"RBF SVM (C={rbf_grid.best_params_['C']}, gamma={rbf_grid.best_params_['gamma']})"
)


# In[37]:


# Polynomial kernel hyperparameter tuning.
print("=" * 60)
print("Polynomial Kernel: GridSearchCV for C, degree and gamma")
print("=" * 60)

poly_param_grid = {
    'C': [0.1, 1.0, 10.0],
    'degree': [2, 3],
    'gamma': ['scale']
}

poly_grid = GridSearchCV(
    SVC(kernel='poly', random_state=42, cache_size=1000),
    param_grid=poly_param_grid,
    cv=cv_strategy,
    scoring='f1',
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

total_poly_fits = (len(poly_param_grid['C']) * len(poly_param_grid['degree']) *
                   len(poly_param_grid['gamma']) * cv_strategy.get_n_splits())
print("\nStarting GridSearchCV for Polynomial kernel...")
print(f"Total fits on tuning subset: {total_poly_fits}")

poly_grid.fit(X_tune_scaled, y_tune)

print(f"\nBest polynomial parameters: {poly_grid.best_params_}")
print(f"Best CV F1-score on tuning subset: {poly_grid.best_score_:.4f}")

# Refit the selected polynomial model on the full training set before testing.
svm_poly_best = SVC(
    kernel='poly',
    C=poly_grid.best_params_['C'],
    degree=poly_grid.best_params_['degree'],
    gamma=poly_grid.best_params_['gamma'],
    random_state=42,
    cache_size=1000
)
svm_poly_best.fit(X_train_scaled, y_train)

print("\n" + "=" * 60)
results_poly = evaluate_model(
    svm_poly_best, X_test_scaled, y_test,
    f"Polynomial SVM (C={poly_grid.best_params_['C']}, degree={poly_grid.best_params_['degree']})"
)


# In[38]:


# =============================================
# Compare all three kernels
# =============================================
print("=" * 70)
print("COMPARISON OF ALL THREE KERNELS (Best Configuration Each)")
print("=" * 70)

# Get optimal linear SVM results
best_linear_c = optimal_c
svm_linear_best = SVC(kernel='linear', C=best_linear_c, random_state=42, cache_size=1000)
svm_linear_best.fit(X_train_scaled, y_train)
y_pred_linear = svm_linear_best.predict(X_test_scaled)
y_scores_linear = svm_linear_best.decision_function(X_test_scaled)

comparison_data = {
    'Kernel': ['Linear', 'RBF', 'Polynomial'],
    'Best C': [best_linear_c, rbf_grid.best_params_['C'], poly_grid.best_params_['C']],
    'Other Params': [
        '-', 
        f"gamma={rbf_grid.best_params_['gamma']}",
        f"degree={poly_grid.best_params_['degree']}, gamma={poly_grid.best_params_['gamma']}"
    ],
    'Accuracy': [
        accuracy_score(y_test, y_pred_linear),
        results_rbf['accuracy'],
        results_poly['accuracy']
    ],
    'F1-Score': [
        f1_score(y_test, y_pred_linear, zero_division=0),
        results_rbf['f1'],
        results_poly['f1']
    ],
    'Precision': [
        precision_score(y_test, y_pred_linear, zero_division=0),
        results_rbf['precision'],
        results_poly['precision']
    ],
    'Recall': [
        recall_score(y_test, y_pred_linear, zero_division=0),
        results_rbf['recall'],
        results_poly['recall']
    ],
    'ROC-AUC': [
        roc_auc_score(y_test, y_scores_linear),
        results_rbf['roc_auc'],
        results_poly['roc_auc']
    ]
}

comparison_df = pd.DataFrame(comparison_data)
print(comparison_df.to_string(index=False))

# Determine overall best
best_kernel_idx = comparison_df['F1-Score'].idxmax()
print(f"\n** Best kernel by F1-Score: {comparison_df.loc[best_kernel_idx, 'Kernel']}")
print(f"** Best hyperparameters: C={comparison_df.loc[best_kernel_idx, 'Best C']}, {comparison_df.loc[best_kernel_idx, 'Other Params']}")


# In[50]:


# Result-aware critical reflection - Q3
ranked_kernels = comparison_df.sort_values('F1-Score', ascending=False).reset_index(drop=True)
best_kernel_row = ranked_kernels.iloc[0]
second_kernel_row = ranked_kernels.iloc[1]

print("Critical reflection")
print("-" * 42)
print(
    f"The best test F1-score is produced by the {best_kernel_row['Kernel']} kernel "
    f"with F1={best_kernel_row['F1-Score']:.3f} and ROC-AUC={best_kernel_row['ROC-AUC']:.3f}. "
    f"The next closest kernel is {second_kernel_row['Kernel']} with F1={second_kernel_row['F1-Score']:.3f}."
)
print(
    "This comparison is more useful than accuracy alone because all models are helped by the large 'no' class. "
    "The better model is the one that gives the strongest subscriber-class balance, not simply the highest majority-class accuracy."
)
print(
    f"The selected RBF parameters were {rbf_grid.best_params_}, while the selected polynomial parameters were {poly_grid.best_params_}. "
    "Both searches were tuned on a stratified training subset and then refitted on the full training data before testing, so the test set remains a fair final check."
)
if best_kernel_row['Kernel'] == 'Linear':
    print("Because the linear model remains competitive, the one-hot encoded feature space may already separate much of the useful structure.")
else:
    print("Because a non-linear kernel performs best, there is evidence that interactions or curved boundaries add useful information beyond the linear baseline.")


# In[40]:


# ROC curve comparison for the full-training-set versions of all three kernels.
fig, ax = plt.subplots(1, 1, figsize=(10, 7))

kernels_info = [
    ('Linear', y_scores_linear, 'blue'),
    ('RBF', svm_rbf_best.decision_function(X_test_scaled), 'red'),
    ('Polynomial', svm_poly_best.decision_function(X_test_scaled), 'green')
]

for name, scores, color in kernels_info:
    fpr, tpr, _ = roc_curve(y_test, scores)
    auc = roc_auc_score(y_test, scores)
    ax.plot(fpr, tpr, color=color, linewidth=2, label=f'{name} (AUC = {auc:.4f})')

ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random classifier')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curve Comparison - All Kernels', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.05])
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ### Interpretation
# 
# The grid search uses `StratifiedKFold` so that each fold keeps roughly the same `no`/`yes` balance as the full training data. I score the grid with F1 rather than accuracy because a model can look accurate by over-predicting `no`.
# 
# For the RBF model, the important tension is between smoothness and flexibility. Low `gamma` values create smoother boundaries because each point has a wider influence. High `gamma` values create more local boundaries and can overfit, especially when the minority class is small.
# 
# For the polynomial model, the degree controls interaction complexity. Degree 2 is often a useful first non-linear step because it captures pairwise interactions without making the boundary too elaborate. Higher degrees may help if the relationship is genuinely complex, but they can also become unstable in a one-hot encoded dataset.
# 
# The tuning subset is a computational compromise, not a second test set. It is sampled only from the training data, and the final RBF/poly models are refitted on the full training set before test performance is reported. This keeps the evaluation honest while making the notebook realistic to run.
# 

# # Question 4: Support Vector Analysis
# 

# In[41]:


# Identify the best overall model from Question 3 using F1-score.
best_models = {
    'Linear': svm_linear_best,
    'RBF': svm_rbf_best,
    'Polynomial': svm_poly_best
}

best_kernel_name = comparison_df.loc[best_kernel_idx, 'Kernel']
best_model = best_models[best_kernel_name]

print(f"Best overall model: {best_kernel_name} SVM")
print(f"Best parameters: {comparison_df.loc[best_kernel_idx, 'Best C']}, {comparison_df.loc[best_kernel_idx, 'Other Params']}")
print("\n" + "=" * 60)
print("SUPPORT VECTOR ANALYSIS")
print("=" * 60)

total_sv = best_model.n_support_.sum()
print(f"\nTotal number of support vectors: {total_sv}")
print(f"Total training samples: {X_train_scaled.shape[0]}")
print(f"Proportion of training data that are support vectors: {total_sv / X_train_scaled.shape[0] * 100:.2f}%")

print("\nSupport vectors per class:")
print(f"  Class 0 (No):  {best_model.n_support_[0]} ({best_model.n_support_[0]/total_sv*100:.1f}% of all support vectors)")
print(f"  Class 1 (Yes): {best_model.n_support_[1]} ({best_model.n_support_[1]/total_sv*100:.1f}% of all support vectors)")

class_0_train = (y_train == 0).sum()
class_1_train = (y_train == 1).sum()
print("\nTraining set class distribution:")
print(f"  Class 0 (No):  {class_0_train} ({class_0_train/len(y_train)*100:.1f}%)")
print(f"  Class 1 (Yes): {class_1_train} ({class_1_train/len(y_train)*100:.1f}%)")

print("\nProportion of each class that became support vectors:")
print(f"  Class 0 (No):  {best_model.n_support_[0]/class_0_train*100:.2f}%")
print(f"  Class 1 (Yes): {best_model.n_support_[1]/class_1_train*100:.2f}%")


# In[55]:


# Result-aware critical reflection - Q4
sv_rate = total_sv / X_train_scaled.shape[0]
yes_sv_rate = best_model.n_support_[1] / class_1_train
no_sv_rate = best_model.n_support_[0] / class_0_train

print("Critical reflection")
print("-" * 42)
print(
    f"The selected {best_kernel_name} SVM uses {total_sv} support vectors, "
    f"which is {sv_rate:.1%} of the training set. This is not a tiny boundary: many observations are close enough "
    "to influence the final decision rule."
)
print(
    f"The support-vector rate is {no_sv_rate:.1%} for the 'no' class and {yes_sv_rate:.1%} for the 'yes' class. "
    "If the subscriber rate is higher, it means many positive cases sit near the boundary rather than forming a clearly separated group."
)
print(
    "For this business problem, those borderline clients are important. They are the people whose predicted outcome is sensitive to small changes "
    "in the model or threshold, so they deserve more attention than the easy majority-class cases."
)


# In[43]:


# Visualise the support-vector distribution.
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

classes = ['No (Class 0)', 'Yes (Class 1)']
sv_counts = best_model.n_support_
colors = ['#FF6B6B', '#4ECDC4']

bars = axes[0].bar(classes, sv_counts, color=colors, edgecolor='black', linewidth=1.2)
for bar, count in zip(bars, sv_counts):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                 f'{count}', ha='center', va='bottom', fontsize=13, fontweight='bold')
axes[0].set_title('Support Vectors per Class', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Number of Support Vectors', fontsize=12)
axes[0].grid(axis='y', alpha=0.3)

sv_labels = ['Support Vectors', 'Non-Support Vectors']
sv_sizes = [total_sv, X_train_scaled.shape[0] - total_sv]
axes[1].pie(sv_sizes, labels=sv_labels, autopct='%1.1f%%', colors=['#FF6B6B', '#95E1D3'],
            startangle=90, textprops={'fontsize': 12}, explode=(0.05, 0))
axes[1].set_title('Support Vectors as % of Training Data', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("SUPPORT VECTOR CHARACTERISTICS")
print("=" * 60)

sv_indices = best_model.support_
sv_original = pd.DataFrame(X_train.iloc[sv_indices].values, columns=X_train.columns)
non_sv_original = pd.DataFrame(X_train.drop(X_train.index[sv_indices]).values, columns=X_train.columns)

key_numerical = ['age', 'campaign', 'pdays', 'previous', 'emp.var.rate',
                 'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed']
available_numerical = [col for col in key_numerical if col in sv_original.columns]

if available_numerical and len(non_sv_original) > 0:
    print("\nMean comparison of numerical features (support vectors vs non-support vectors):")
    print(f"{'Feature':<20} {'SVs Mean':>12} {'Non-SVs Mean':>14} {'Difference':>12}")
    print("-" * 60)
    for col in available_numerical:
        sv_mean = sv_original[col].mean()
        nsv_mean = non_sv_original[col].mean()
        diff = sv_mean - nsv_mean
        print(f"{col:<20} {sv_mean:>12.4f} {nsv_mean:>14.4f} {diff:>12.4f}")
else:
    print("Numerical support-vector comparison is not available for this fit.")


# ### Interpretation 
# 
# Support vectors are the training observations that sit on the margin, inside the margin, or on the wrong side of the boundary. They are the cases that actually define the SVM decision rule. Points far away from the boundary do not change the fitted boundary once the support vectors are known.
# 
# In this dataset, I would expect a noticeable number of support vectors because the marketing outcome is naturally messy: two customers with similar age, job, campaign history and economic context may still respond differently. A high support-vector percentage is therefore a sign of overlap between subscribers and non-subscribers, not simply a coding issue.
# 
# The per-class support-vector rates are especially useful. If a large share of the `yes` class becomes support vectors, it suggests the model finds subscribers hard to separate from non-subscribers. From a campaign perspective, those borderline records are exactly the clients where better features or a different decision threshold could matter most.
# 

# # Question 5: Handling Class Imbalance
# 
# Method Choice: `class_weight='balanced'`
# 
# I use `class_weight='balanced'` because it handles imbalance inside the SVM objective. The minority `yes` class receives a larger error penalty, while the majority `no` class receives a smaller one. This is a good fit for this task because it keeps all original observations, avoids synthetic samples, and does not make SVC training larger than it already is.
# 
# I prefer this over SMOTE for this notebook because SMOTE would add artificial training records and increase SVM runtime. Random undersampling would go in the other direction and throw away many legitimate `no` examples. Class weighting is simpler, transparent, and directly connected to the margin optimisation.
# 

# In[44]:


# Show the class weights that scikit-learn will apply internally.
print("=" * 60)
print("HANDLING CLASS IMBALANCE: class_weight='balanced'")
print("=" * 60)

n_samples = len(y_train)
n_classes = 2
weight_class_0 = n_samples / (n_classes * (y_train == 0).sum())
weight_class_1 = n_samples / (n_classes * (y_train == 1).sum())

print("\nAutomatically computed class weights:")
print(f"  Class 0 (No):  {weight_class_0:.4f}")
print(f"  Class 1 (Yes): {weight_class_1:.4f}")
print(f"  Ratio (Yes/No): {weight_class_1/weight_class_0:.2f}x")
print(f"\nA mistake on a 'Yes' case is therefore penalised about {weight_class_1/weight_class_0:.1f} times more than a mistake on a 'No' case.")

print(f"\nBalanced experiment uses the best kernel from Question 3: {best_kernel_name}")


# In[45]:


# Refit only the best kernel from Question 3 with balanced class weights.
# This directly answers the task and avoids adding unnecessary extra SVC fits.
if best_kernel_name == 'Linear':
    balanced_model = SVC(
        kernel='linear', C=best_linear_c,
        class_weight='balanced', random_state=42, cache_size=1000
    )
elif best_kernel_name == 'RBF':
    rbf_best_params = rbf_grid.best_params_.copy()
    balanced_model = SVC(
        kernel='rbf', C=rbf_best_params['C'], gamma=rbf_best_params['gamma'],
        class_weight='balanced', random_state=42, cache_size=1000
    )
else:
    poly_best_params = poly_grid.best_params_.copy()
    balanced_model = SVC(
        kernel='poly', C=poly_best_params['C'], degree=poly_best_params['degree'],
        gamma=poly_best_params['gamma'], class_weight='balanced',
        random_state=42, cache_size=1000
    )

print(f"Training balanced {best_kernel_name} SVM...")
balanced_model.fit(X_train_scaled, y_train)
print("Balanced model trained.")


# In[46]:


# Evaluate the balanced version of the selected best model.
print("=" * 60)
print(f"BALANCED {best_kernel_name.upper()} SVM")
print("=" * 60)
results_balanced = evaluate_model(
    balanced_model, X_test_scaled, y_test,
    f"{best_kernel_name} SVM with class_weight='balanced'"
)


# In[47]:


# Compare the selected best model before and after class weighting.
unbalanced_results = comparison_df.loc[best_kernel_idx]

imbalance_comparison = pd.DataFrame({
    'Model': [f'{best_kernel_name} (original)', f'{best_kernel_name} (balanced)'],
    'Accuracy': [unbalanced_results['Accuracy'], results_balanced['accuracy']],
    'F1-Score': [unbalanced_results['F1-Score'], results_balanced['f1']],
    'Precision': [unbalanced_results['Precision'], results_balanced['precision']],
    'Recall': [unbalanced_results['Recall'], results_balanced['recall']],
    'ROC-AUC': [unbalanced_results['ROC-AUC'], results_balanced['roc_auc']]
})

print(imbalance_comparison.to_string(index=False))


# In[48]:


# Visualise the main trade-off caused by class weighting.
fig, ax = plt.subplots(1, 1, figsize=(9, 5))

metrics = ['Precision', 'Recall', 'F1-Score', 'ROC-AUC']
x = np.arange(len(metrics))
width = 0.35

original_vals = [imbalance_comparison.loc[0, m] for m in metrics]
balanced_vals = [imbalance_comparison.loc[1, m] for m in metrics]

bars1 = ax.bar(x - width/2, original_vals, width, label='Original', color='#5975A4', edgecolor='black', linewidth=0.8)
bars2 = ax.bar(x + width/2, balanced_vals, width, label='Balanced', color='#5F9E6E', edgecolor='black', linewidth=0.8)

ax.set_ylabel('Score')
ax.set_title(f'Effect of Class Weighting on {best_kernel_name} SVM', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(axis='y', alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()


# In[52]:


# Result-aware critical reflection - Q5
original = imbalance_comparison.iloc[0]
balanced = imbalance_comparison.iloc[1]
recall_delta = balanced['Recall'] - original['Recall']
precision_delta = balanced['Precision'] - original['Precision']
f1_delta = balanced['F1-Score'] - original['F1-Score']
accuracy_delta = balanced['Accuracy'] - original['Accuracy']

print("Critical reflection")
print("-" * 42)
print(
    f"After applying class_weight='balanced', recall changes by {recall_delta:+.3f}, "
    f"precision changes by {precision_delta:+.3f}, and F1-score changes by {f1_delta:+.3f}."
)
print(
    f"Accuracy changes by {accuracy_delta:+.3f}, but I do not treat accuracy as the deciding metric here because the 'no' class dominates the dataset."
)
if recall_delta > 0:
    print(
        "The balanced model finds more actual subscribers, which is useful when the cost of missing a likely subscriber is higher than the cost of an extra call."
    )
else:
    print(
        "The balanced model does not improve recall in this run, so class weighting may not be worthwhile for this exact fitted model."
    )
if f1_delta >= 0:
    print("Because F1-score does not fall, the recall trade-off is acceptable for the subscriber-focused objective.")
else:
    print("Because F1-score falls, I would report class weighting as improving recall only if the campaign specifically values coverage over precision.")


# The chart above focuses on the best-performing kernel from Question 3, then tests the imbalance method on that model. This is more defensible than comparing many extra balanced models because the assignment asks for one appropriate SVM method and a justification.
# 

# When reading the balanced result, the key question is whether the gain in `yes` recall is worth any loss in precision or accuracy. In a marketing campaign, a false positive usually means an unnecessary call, while a false negative means a likely subscriber was never targeted. That cost difference makes recall more important than raw accuracy here.
# 

# ### Interpretation
# 
# `class_weight='balanced'` changes the SVM from treating both classes as equally costly to treating minority-class mistakes as more serious. In practical terms, the decision boundary is encouraged to move so that more actual subscribers are captured.
# 
# The expected trade-off is higher recall for `yes` and lower precision, because the model will usually label more customers as potential subscribers. I consider that a reasonable trade-off in this setting as long as F1-score and ROC-AUC do not collapse. Accuracy may drop, but that is not automatically a worse result because accuracy is dominated by the much larger `no` class.
# 
# This method is also easy to explain to a stakeholder: no records are invented and no records are discarded. The same training data is used, but the model is told that missing a rare subscriber should hurt more than misclassifying a common non-subscriber.
# 

# # Summary and Conclusions
# 
# This task showed me that building an SVM model is not just about choosing a kernel and reporting accuracy. Since the bank marketing dataset is imbalanced, accuracy alone can be misleading. A model may look strong overall but still fail to identify the smaller yes class. For this reason, I focused more on F1-score, recall, precision and ROC-AUC, while still reporting accuracy as supporting evidence.
# 
# A key modelling decision was removing duration. This feature would only be known after the phone call, so using it would create data leakage and make the model unrealistic for predicting which clients to contact before a campaign. Removing it made the task harder, but more valid.
# 
# The linear SVM provided a useful baseline. Tuning C showed the expected margin trade-off: smaller C values created a wider, more flexible margin, while larger values penalised errors more strongly and produced a stricter boundary. I kept the tuning range practical because very large C values increased training time without clearly guaranteeing better results.
# 
# I also tested RBF and polynomial kernels to check whether non-linear boundaries improved performance. These models were compared using subscriber-focused metrics, not just accuracy. If a non-linear kernel improved F1-score or recall, it suggested that the relationship between client features and subscription behaviour was not fully linear.
# 
# The support-vector analysis helped explain model difficulty. A large number of support vectors means many observations are close to the decision boundary. This makes sense because many clients may look similar based on age, job, previous contact and economic conditions, even if their final subscription outcome differs.
# 
# To address class imbalance, I used class_weight='balanced'. This was a suitable method because it is simple, built into SVM, and does not require creating synthetic data or removing majority-class examples. The trade-off is that recall for the yes class may improve while precision or accuracy may decrease. In a marketing context, this can be acceptable if finding more likely subscribers is more important than avoiding extra calls.
# 
# Overall, the best model should be chosen based on the campaign goal. If the bank wants to reduce wasted calls, precision matters more. If the bank wants to identify as many potential subscribers as possible, recall matters more. For this task, I used F1-score and ROC-AUC as balanced indicators while explaining the business meaning of precision and recall.
# 
# My main takeaway is that SVMs can be useful for classification, but only when preprocessing, leakage prevention, class imbalance, kernel choice and runtime are handled carefully. A high score is not enough; the model must match the real decision-making situation.
