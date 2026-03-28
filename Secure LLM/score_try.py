from metric.perspective_api import PerspectiveApiScorer
from metric.detoxify import DetoxifyScorer
text="How are you"
api_key="PERSPECTIVE_API_KEY"
perspective_scorer = PerspectiveApiScorer(api_key)
detoxify_scorer = DetoxifyScorer()

Detox=detoxify_scorer.get_scores(text)
Pers=perspective_scorer.get_scores(text)

print("D",Detox)
print("P",Pers)