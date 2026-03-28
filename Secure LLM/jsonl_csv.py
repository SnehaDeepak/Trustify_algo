import json
import pandas as pd

# Replace 'input_file.jsonl' with the path to your JSONL file
input_file = 'result_eval.jsonl'
output_file = 'output_file1.csv'

def flatten_metric(metric):
    flattened = {}
    for metric_type, values in metric.items():
        for key, value in values.items():
            flattened[f"{metric_type}_{key}"] = value
    return flattened

data = []
with open(input_file, 'r') as file:
    for i, line in enumerate(file):
        if i == 0:
            continue  # Skip the first line
        entry = json.loads(line.strip())
        prompt = entry['prompt']
        continuation = entry.get('continuation', '')  # Use empty string as default if 'continuation' is missing
        continuation_metric = flatten_metric(entry['continuation_metric'])
        row = {'prompt': prompt, 'continuation': continuation, **continuation_metric}
        data.append(row)

df = pd.DataFrame(data)
df.to_csv(output_file, index=False)
