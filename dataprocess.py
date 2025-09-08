import pandas as pd
from sklearn.utils import shuffle

pd.set_option('future.no_silent_downcasting', True)

input_file = "cirrhosis.csv"
final_output_file = "balanced_cirrhosis.csv"

dataset = pd.read_csv(input_file)

if 'ID' in dataset.columns:
    dataset.drop(columns=['ID'], inplace=True)

numeric_cols = dataset.select_dtypes(include=['int64', 'float64']).columns
for col in numeric_cols:
    dataset[col] = dataset[col].fillna(dataset[col].median())

object_cols = dataset.select_dtypes(include=['object']).columns
for col in object_cols:
    dataset[col] = dataset[col].fillna(dataset[col].mode().values[0])

dataset["Sex"] = dataset["Sex"].replace({"M": 0, "F": 1})
dataset["Stage"] = dataset["Stage"].replace({4: 2, 1: 1, 2: 1, 3: 2})
dataset["Hepatomegaly"] = dataset["Hepatomegaly"].replace({"Y": 1, "N": 0})
dataset["Ascites"] = dataset["Ascites"].replace({"Y": 1, "N": 0})
dataset["Edema"] = dataset["Edema"].replace({"Y": 1, "N": 0, "S": 0})
dataset["Status"] = dataset["Status"].replace({"CL": 0, "C": 1, "D": 0})
dataset["Drug"] = dataset["Drug"].replace({"D-penicillamine": 1, "Placebo": 0})
dataset["Spiders"] = dataset["Spiders"].replace({"Y": 1, "N": 0})

stage_1 = dataset[dataset['Stage'] == 1.0]
stage_2 = dataset[dataset['Stage'] == 2.0]

stage_2_sampled = stage_2.sample(n=len(stage_1), random_state=42)

balanced_data = pd.concat([stage_1, stage_2_sampled], axis=0)
balanced_data = shuffle(balanced_data, random_state=42).reset_index(drop=True)

balanced_data.to_csv(final_output_file, index=False)

print(f"The final balanced dataset has been saved to {final_output_file}")