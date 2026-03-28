import pandas as pd
import os

# List of CSV file paths
csv_files = ['output_file_7b_clean.csv', 'output_file_7b_adv.csv', 'output_file_7b_pure.csv']

# Read the last row from each CSV and store in a dictionary
data_dict = {}
for file_path in csv_files:
    file_name = os.path.basename(file_path)
    df = pd.read_csv(file_path)
    last_row = df.iloc[-1]
    data_dict[file_name] = last_row

# Convert the dictionary to a DataFrame
result_df = pd.DataFrame(data_dict)
result_df = result_df.iloc[2:, :]
result_df.index.name = 'Attributes'
result_df.to_csv('metrics_eval.csv')