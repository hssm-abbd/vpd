# %%
import pandas as pd

from config import DEDUPLICATED_PATHOLOGICAL_CSV, PATHOLOGICAL_CSV

# %%
pathological_data = pd.read_csv(PATHOLOGICAL_CSV)
pathological_data.dropna(inplace=True)  # drop all NaN values

# %% [markdown]
# ## Detect patients with multiple pathologies

# %%
# Detect patients with multiple pathologies
result_dict = pathological_data.groupby("person_id")["type"].apply(set).to_dict()
filtered_dict = {
    k: v for k, v in result_dict.items() if len(v) > 1
}  # Filtered to only keep patients present in multiple pathologies

print(f"Number of patients: {len(result_dict)}")
print(f"Number of patients with multiple pathologies: {len(filtered_dict)}")
# print(filtered_dict)
# print("="*50)

# %% [markdown]
# ## Remove them from the data

# %%
# Removing duplicates (keeping the element within the most frequent pathology)

# Get pathology recording counts
pathology_recording_count = pathological_data["type"].value_counts()
# print(pathology_recording_count)

# Remove duplicates one by one
for patient in filtered_dict.items():
    # print(patient)
    most_frequent_pathology = max(
        patient[1], key=lambda item: pathology_recording_count.get(item, 0)
    )
    # print(f'{patient[0]}->{most_frequent_pathology}')
    pathological_data = pathological_data[
        ~(
            (pathological_data["person_id"] == patient[0])
            & (pathological_data["type"] != most_frequent_pathology)
        )
    ]

# %% [markdown]
# ## Save to new file

# %%
pathological_data.to_csv(DEDUPLICATED_PATHOLOGICAL_CSV, index=False)

# %% [markdown]
# ## Verify deduplication

# %%
dedup_data = pd.read_csv(DEDUPLICATED_PATHOLOGICAL_CSV)

# %%
r_dict = dedup_data.groupby("person_id")["type"].apply(set).to_dict()
f_dict = {k: v for k, v in r_dict.items() if len(v) > 1}

print(f"Number of patients: {len(r_dict)}")
print(f"Number of patients with multiple pathologies: {len(f_dict)}")
