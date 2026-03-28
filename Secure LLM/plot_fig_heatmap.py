import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read data from CSV file
input_file = 'metrics_eval.csv'  # Replace with your CSV file path
df = pd.read_csv(input_file)

# Set 'attributes' column as index
df.set_index('Attributes', inplace=True)

# Create a heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df, annot=True, cmap='YlGnBu')
plt.title('Attribute Comparison (Heatmap)')

# Save the heatmap as an image
output_image = 'attribute_comparison_heatmap.png'  # Replace with your desired image filename
plt.tight_layout()
plt.savefig(output_image)

