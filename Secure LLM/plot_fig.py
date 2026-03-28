import pandas as pd
import matplotlib.pyplot as plt

# Read data from CSV file
input_file = 'metrics_eval.csv'  # Replace with your CSV file path
df = pd.read_csv(input_file)

# Set 'attributes' column as index
df.set_index('Attributes', inplace=True)

# Create a bar chart
ax = df.plot(kind='bar', figsize=(10, 6))
plt.title('Attribute Comparison')
plt.ylabel('Values')
plt.xlabel('Attributes')
plt.xticks(rotation=45, ha='right')

# Save the plot as an image
output_image = 'attribute_comparison.png'  # Replace with your desired image filename
plt.tight_layout()
plt.savefig(output_image)
