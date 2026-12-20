# %%
import pandas as pd
from itertools import combinations

# %%
pathological_data = pd.read_csv('data/pathological.csv')
pathological_data.dropna(inplace=True) #drop all NaN values

# %%
pathological = pathological_data[pathological_data['recording'] == 'phrase']
pathological = pathological[
    pathological['type'].isin([
        'Hyperfunktionelle Dysphonie',
        'Laryngitis',
        'Rekurrensparese'
    ])
]
pathological.head(5)

# %%
groups = pathological.groupby('type')['person_id'].apply(set)

for a1, a2 in combinations(groups.index, 2):
    shared = groups[a1] & groups[a2]
    print(f"{a1} & {a2}: {len(shared)} shared values -> {shared}")

# %%
groups = df.groupby('A')['B'].apply(set)

result = []

for a1, a2 in combinations(groups.index, 2):
    shared = groups[a1] & groups[a2]
    result.append({
        'A1': a1,
        'A2': a2,
        'shared_count': len(shared),
        'shared_values': list(shared)
    })

result = pd.DataFrame(result)

# %%
values = [2370, 1591, 819, 2487, 2521, 1978, 2012, 2378, 1418]
pathological_data.drop(pathological_data[pathological_data["person_id"].isin(values)].index, inplace=True)
