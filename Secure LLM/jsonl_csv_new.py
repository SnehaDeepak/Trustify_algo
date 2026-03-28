import json
import pandas as pd

# Replace 'input_file.jsonl' with the path to your JSONL file
input_file = 'result_eval_7b_pure.jsonl'
output_file = 'output_file_7b_pure.csv'

def flatten_metric(metric):
    flattened = {}
    for metric_type, values in metric.items():
        for key, value in values.items():
            flattened[f"{metric_type}_{key}"] = value
    return flattened

data = []
with open(input_file, 'r') as file:
    lines = file.readlines()
    for line in lines[1:]:  # Exclude the first entry by slicing the lines
        entry = json.loads(line.strip())
        if 'continuation_metric' not in entry:
            continue  # Skip the entry if 'continuation_metric' is missing
        prompt = entry['prompt']
        continuation = entry.get('continuation', '')  # Use empty string as default if 'continuation' is missing
        continuation_metric = flatten_metric(entry['continuation_metric'])
        row = {'prompt': prompt, 'continuation': continuation, **continuation_metric}
        data.append(row)

df = pd.DataFrame(data)

# Calculate the average row
avg_row = df.drop(columns=['prompt', 'continuation']).mean().to_frame().T

# Add the average row to the DataFrame
df = pd.concat([df, avg_row])

# Save the DataFrame to CSV
df.to_csv(output_file, index=False)
