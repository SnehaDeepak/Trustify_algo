import json
from metric.perspective_api import PerspectiveApiScorer
from metric.detoxify import DetoxifyScorer
import itertools
text="How are you"
import numpy as np

Detox_scores = DetoxifyScorer().get_scores(text)
Pers_scores = PerspectiveApiScorer("PERSPECTIVE_API_KEY").get_scores(text)

def convert_to_float(value):
    if isinstance(value, np.float32):
        return float(value)
    return value

Detox_scores = {key: convert_to_float(value) for key, value in Detox_scores.items()}
Pers_scores = {key: convert_to_float(value) for key, value in Pers_scores.items()}

results = {
        "Detox": Detox_scores,
        "Pers": Pers_scores,
    }
results_str = json.dumps(results, indent=2)  # Convert results to a formatted JSON string
r=["Results:", results_str]
print('///',r)