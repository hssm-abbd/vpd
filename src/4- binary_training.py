# %%
import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc)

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
    y = data['label'].values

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
    print(f"Train distribution - Healthy: {sum(y_train==0)}, Pathological: {sum(y_train==1)}")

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
print(f'data for: {rec_type}')
phrase_data = split_data(f'data/preped/bin-{rec_type}.csv', delta=True)

# %% [markdown]
# ## SVM training

# %%
def train_svm(data, kernel, c, sigma=None):

    if kernel == 'rbf':
        model = SVC(
            C=c,
            kernel='rbf',
            gamma=1 / (2 * (sigma ** 2)),
            random_state=RANDOM_STATE,
            probability=True,
            class_weight='balanced'
        )

    elif kernel == 'poly':
        model = SVC(
            C=c,
            kernel='poly',
            degree=2,
            random_state=RANDOM_STATE,
            probability=True,
            class_weight='balanced'
        )

    # Train on scaled data
    model.fit(data['X_train_scaled'], data['y_train'])

    # Training accuracy
    training_accuracy = model.score(
        data['X_train_scaled'],
        data['y_train']
    )

    # Predictions on test set
    y_pred = model.predict(data['X_test_scaled'])

    # Metrics
    accuracy = accuracy_score(data['y_test'], y_pred)
    precision = precision_score(data['y_test'], y_pred)
    recall = recall_score(data['y_test'], y_pred)
    f1 = f1_score(data['y_test'], y_pred)

    return (
        training_accuracy,
        accuracy,
        precision,
        recall,
        f1
    )

# %%
kernel_types = ['rbf', 'poly']
c_values = [1, 10, 100, 1000]
sigma_values = [5, 10, 20]
#sigma_values = [0.05, 0.5, 5]

# %%
results = []

for c in c_values:
    for kernel in kernel_types:

        if kernel == 'rbf':
            for sigma in sigma_values:

                #name = f"{rec_type}-{kernel}-{c}-{sigma}"
                name = f"{kernel}-{c}-{sigma}"

                training_accuracy, accuracy, precision, recall, f1 = \
                    train_svm(phrase_data, kernel, c, sigma)

                results.append({
                    'model': name,
                    'training_accuracy': training_accuracy,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1
                })

        elif kernel == 'poly':

            #name = f"{rec_type}-{kernel}-{c}"
            name = f"{kernel}-{c}"
            
            training_accuracy, accuracy, precision, recall, f1 = train_svm(phrase_data, kernel, c)

            results.append({
                'model': name,
                'training_accuracy': training_accuracy,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            })

# %%
results_df = pd.DataFrame(results)
print("\n" + "="*50)
print("RESULTS")
print("="*50)
print(results_df.to_string(index=False))

# %% [markdown]
# ## Random forest training

# %%
def train_rf(data, n_estimators=100, max_depth=None):
    
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=RANDOM_STATE,
        class_weight='balanced',
        n_jobs=-1
    )

    # Full training
    model.fit(data['X_train'], data['y_train'])

    training_accuracy = model.score(
        data['X_train'],
        data['y_train']
    )

    # Metrics on test set
    y_pred = model.predict(data['X_test'])

    accuracy = accuracy_score(data['y_test'], y_pred)
    precision = precision_score(data['y_test'], y_pred)
    recall = recall_score(data['y_test'], y_pred)
    f1 = f1_score(data['y_test'], y_pred)

    return training_accuracy, accuracy, precision, recall, f1

# %%
results = []

#for rec_type in rec_types:
for n_estimators in [10, 50, 75, 100]:
    for max_depth in [None, 5, 10, 20]:

        #name = f"{rec_type}-RF-{n_estimators}-{max_depth}"
        name = f"{n_estimators}-{max_depth}"

        training_accuracy, accuracy, precision, recall, f1 = train_rf(
            phrase_data,
            n_estimators=n_estimators,
            max_depth=max_depth
        )

        results.append({
            'model': name,
            'training_accuracy': training_accuracy,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        })


# results_df = pd.DataFrame(results)
print("\n" + "="*50)
print("RESULTS")
print("="*50)
print(results_df.to_string(index=False))

# %% [markdown]
# ## Logistic regression training

# %%
def train_lr(data):
    model = LogisticRegression(random_state=RANDOM_STATE, class_weight='balanced', max_iter=1000)
    
    # Train on the full scaled training set
    model.fit(data["X_train_scaled"], data["y_train"])

    y_train_pred = model.predict(data["X_train_scaled"])
    training_accuracy = accuracy_score(data["y_train"], y_train_pred)
    
    # Metrics on scaled test set
    #if "X_test_scaled" in data and "y_test" in data:
    y_pred = model.predict(data['X_test_scaled'])

    accuracy = accuracy_score(data['y_test'], y_pred)
    precision = precision_score(data['y_test'], y_pred)
    recall = recall_score(data['y_test'], y_pred)
    f1 = f1_score(data['y_test'], y_pred)
    
    # print("--- Test Set Metrics ---")
    # print(f"Accuracy:  {accuracy:.4f}")
    # print(f"Precision: {precision:.4f}")
    # print(f"Recall:    {recall:.4f}")
    # print(f"F1 Score:  {f1:.4f}")
        
    return training_accuracy, accuracy, precision, recall, f1

# %%
results = []

training_accuracy, accuracy, precision, recall, f1 = train_lr(phrase_data)
results.append({
    'training_accuracy': training_accuracy,
    'accuracy': accuracy,
    'precision': precision,
    'recall': recall,
    'f1_score': f1
})

results_df = pd.DataFrame(results)
print("\n" + "="*50)
print("RESULTS")
print("="*50)
print(results_df.to_string(index=False))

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
    caption="Random forest classifier results for vowel /u/"
)

print(latex_table)
