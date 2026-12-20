# %%
import pandas as pd

# %%
pathological_data = pd.read_csv('data/deduplicated_pathological.csv')
pathological_data.dropna(inplace=True) #drop all NaN values

# %%
values = [2370, 1591, 819, 2487, 2521, 1978, 2012, 2378, 1418]
pathological_data.drop(pathological_data[pathological_data["person_id"].isin(values)].index, inplace=True)

# %%
# rec_type = 'phrase'
# rec_type = 'a_n'
# rec_type = 'i_n'
rec_type = 'u_n'

# %%
pathological_data.drop(pathological_data[pathological_data["recording"] != rec_type].index, inplace=True)
print(pathological_data['type'].value_counts())

# %%
pathological_data = pathological_data[
    pathological_data["type"].isin(
        pathological_data["type"].value_counts().nlargest(3).index
    )
]

# %%
#save to a file
pathological_data.to_csv(f"data/preped/multi-{rec_type}.csv", index=False)
