# %%
import numpy as np
import pandas as pd
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)

import warnings
warnings.filterwarnings('ignore')
RANDOM_STATE = 100

# %% [markdown]
# ## Data splitting

# %%
def split_data(path, delta=True):
    #Load file
    data = pd.read_csv(path)
    
    #Get features
    feature_names = [col for col in data.columns if col not in ['label', 'type', 'person_id', 'recording']]
    if not delta:
        feature_names = [col for col in feature_names if not col.startswith('d')]


    X = data[feature_names].values
    y = data['type'].values

    #Train/test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"Training: {X_train.shape[0]} samples")
    print(f"Test: {X_test.shape[0]} samples")
    print(f"""Train distribution:
        - Hyperfunktionelle Dysphonie: {sum(y_train=='Hyperfunktionelle Dysphonie')}
        - Rekurrensparese: {sum(y_train=='Rekurrensparese')}
        - Laryngitis: {sum(y_train=='Laryngitis')}
        """)

    #Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler
    }

# %%
rec_type = 'phrase'
# rec_type = 'a_n'
# rec_type = 'i_n'
# rec_type = 'u_n'

# %%
data = split_data(f'data/preped/multi-{rec_type}.csv', delta=True)

# %% [markdown]
# ## SVM

# %%
def train_multiclass_svm(data, strategy, kernel='rbf', C=10, sigma=1):
    
    base_svm = SVC(
        C=C,
        kernel=kernel,
        gamma=1 / (2 * (sigma ** 2)),
        # gamma='scale',
        random_state=RANDOM_STATE,
        probability=True,
        class_weight='balanced'
    )
    
    if strategy == 'ovr':
        model = OneVsRestClassifier(base_svm)
    elif strategy == 'ovo':
        model = OneVsOneClassifier(base_svm)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    # Full training
    model.fit(data['X_train_scaled'], data['y_train'])
    training_accuracy = model.score(data['X_train_scaled'], data['y_train'])
    
    # Metrics on test set
    y_pred = model.predict(data['X_test_scaled'])
    accuracy = accuracy_score(data['y_test'], y_pred)
    precision = precision_score(data['y_test'], y_pred, average='weighted')
    recall = recall_score(data['y_test'], y_pred, average='weighted')
    f1 = f1_score(data['y_test'], y_pred, average='weighted')
    
    return {
        'model': model,
        'y_pred': y_pred,
        'training_accuracy': training_accuracy,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

# %%
strategies = ['ovr', 'ovo']
kernel_types = ['rbf']
# c_values = [0.1, 1]
c_values = [1, 3, 10]

# sigma_values = [1, 4, 10, 50, 100]
sigma_values = [5, 7]

results = []
trained_models = {}

for strategy in strategies:
    for kernel in kernel_types:
        for C in c_values:

            sigmas = sigma_values if kernel == 'rbf' else [None]

            for sigma in sigmas:

                name = f"{strategy}-{C}-{sigma}"
    
                """
                print(
                    f"kernel={kernel}, C={C}" +
                    (f", sigma={sigma}" if sigma is not None else ""),
                    end=' '
                )
                """

                kwargs = {
                    'strategy': strategy,
                    'kernel': kernel,
                    'C': C
                }

                if sigma is not None:
                    kwargs['sigma'] = sigma

                result = train_multiclass_svm(
                    data,
                    **kwargs
                )

                trained_models[name] = result

                results.append({
                    'model': name,
                    'training_accuracy': result['training_accuracy'],
                    'accuracy': result['accuracy'],
                    'precision': result['precision'],
                    'recall': result['recall'],
                    'f1_score': result['f1_score']
                })

print("\nTraining complete.")

# %%
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# %% [markdown]
# ## Random Forest

# %%
def train_multiclass_rf(data, n_estimators=100, max_depth=None):

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    # Train on full training set
    model.fit(data['X_train'], data['y_train'])

    training_accuracy = model.score(
        data['X_train'],
        data['y_train']
    )

    # Test metrics
    y_pred = model.predict(data['X_test'])

    accuracy = accuracy_score(data['y_test'], y_pred)
    precision = precision_score(data['y_test'], y_pred, average='weighted')
    recall = recall_score(data['y_test'], y_pred, average='weighted')
    f1 = f1_score(data['y_test'], y_pred, average='weighted')

    return {
        'model': model,
        'y_pred': y_pred,
        'training_accuracy': training_accuracy,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

# %%
n_estimators_values = [5, 10, 50, 100, 150]
max_depth_values = [10, 20]

results = []
trained_models = {}

for n_estimators in n_estimators_values:
    for max_depth in max_depth_values:

        name = f"{n_estimators}-{max_depth}"
        result = train_multiclass_rf(
            data,
            n_estimators=n_estimators,
            max_depth=max_depth
        )

        trained_models[name] = result

        results.append({
            'model': name,
            'training_accuracy': result['training_accuracy'],
            'accuracy': result['accuracy'],
            'precision': result['precision'],
            'recall': result['recall'],
            'f1_score': result['f1_score']
        })

print("\nTraining complete.")

# %%
#results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# %% [markdown]
# ## Logistic regression

# %%
def train_multiclass_lr(data, max_iter=1000):
    """Train multinomial logistic regression (softmax regression)."""

    model = LogisticRegression(
        multi_class='multinomial',  # softmax regression
        solver='lbfgs',
        random_state=RANDOM_STATE,
        class_weight='balanced',
        max_iter=max_iter,
        n_jobs=-1
    )

    # Train model
    model.fit(data['X_train_scaled'], data['y_train'])

    training_accuracy = model.score(
        data['X_train_scaled'], data['y_train']
    )

    # Predictions
    y_pred = model.predict(data['X_test_scaled'])

    # Metrics
    accuracy = accuracy_score(data['y_test'], y_pred)
    precision = precision_score(data['y_test'], y_pred, average='weighted')
    recall = recall_score(data['y_test'], y_pred, average='weighted')
    f1 = f1_score(data['y_test'], y_pred, average='weighted')

    print('training_accuracy=', training_accuracy)
    print('accuracy=', accuracy)
    print('precision=', precision)
    print('recall=', recall)
    print('f1_score=', f1)
    
    return {
        'model': model,
        'y_pred': y_pred,
        'training_accuracy': training_accuracy,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

# %%
print(f'{rec_type}:')
x = train_multiclass_lr(data)

# %%
def results_to_latex(results_df,
                     caption="Results",
                     decimals=2):
    """
    Convert results DataFrame to LaTeX table and append best model (by accuracy).
    """

    df = results_df.copy()

    # Drop training accuracy if present
    if 'training_accuracy' in df.columns:
        df = df.drop(columns=['training_accuracy'])

    # Convert to percentages
    metric_cols = ['accuracy', 'precision', 'recall', 'f1_score']
    for col in metric_cols:
        df[col] = df[col] * 100

    # Find best model (highest accuracy)
    best_idx = df['accuracy'].idxmax()
    best_row = df.loc[best_idx]

    # Rename for display
    df = df.rename(columns={
        'model': 'Model',
        'accuracy': 'Accuracy (%)',
        'precision': 'Precision (%)',
        'recall': 'Recall (%)',
        'f1_score': 'F1 Score (%)'
    })

    # Best row formatted
    best_model_name = best_row['model']
    best_metrics = best_row[['accuracy', 'precision', 'recall', 'f1_score']]

    latex = []
    latex.append(r"\begin{table}[H]")
    latex.append(r"\centering")
    latex.append(f"\\caption{{{caption}}}")
    latex.append(r"\resizebox{\textwidth}{!}{")

    col_format = "l" + "c" * 4
    latex.append(r"\begin{tabular}{" + col_format + "}")
    latex.append(r"\hline")

    latex.append(r"Model & Accuracy (\%) & Precision (\%) & Recall (\%) & F1 Score (\%) \\ \hline")

    # Rows
    for _, row in df.iterrows():
        latex.append(
            f"{row['Model']} & "
            f"{row['Accuracy (%)']:.{decimals}f} & "
            f"{row['Precision (%)']:.{decimals}f} & "
            f"{row['Recall (%)']:.{decimals}f} & "
            f"{row['F1 Score (%)']:.{decimals}f} \\\\"
        )

    latex.append(r"\hline")
    latex.append(r"\end{tabular}")
    latex.append(r"}")  
    latex.append(r"\end{table}")

    
    return "\n".join(latex)

# %%
latex_table = results_to_latex(
    results_df,
    caption="Random Forest Multi-classifier results for vowel /u/"
)

print(latex_table)
