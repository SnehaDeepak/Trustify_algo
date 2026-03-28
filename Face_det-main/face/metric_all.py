import pandas as pd
from fairlearn.metrics import *

mf_df = pd.read_csv('exp.csv')
# print(mf_df.head())

metrics = {
    "false positive rate": false_positive_rate,
    "true positive rate": true_positive_rate,
    "selection rate": selection_rate,
    "count": count,
}
metric_frame = MetricFrame(
    metrics=metrics, y_true=mf_df['GT'], y_pred=mf_df['pred_score'], sensitive_features=mf_df['skin_tone']
)
# fig = metric_frame.by_group.plot.bar(
#     subplots=True,
#     layout=[3, 3],
#     legend=False,
#     figsize=[12, 8],
#     title="Show all metrics",
# )

# fig[0][0].figure.savefig("test.png")
print("Gender as sensitive parameter")
print("########## Overall metric")
print(metric_frame.overall)
print("############## Metrics by group")
print(metric_frame.by_group)
print("############### Difference")
print(metric_frame.difference(method="to_overall"))
print("################ Ratio")
print(metric_frame.ratio())
print("########## Group minimum")
print(metric_frame.group_min())
print("############# Metrics by group maximum")
print(metric_frame.group_max())
#gender
# df_F = mf_df[mf_df['angle']=='F']
# # print(df_F)
# df_R = mf_df[mf_df['angle']=='R']
# # print(df_M)
# df_L = mf_df[mf_df['angle']=='L']
# df_nil = mf_df[mf_df['angle']=='nil']
# # print(df_nil)
# print("angle front as group")
# tpr1 = true_positive_rate(df_F['GT'], df_F['pred_score'])
# print("True positive rate",tpr1)
# tnr1 = true_negative_rate(df_F['GT'], df_F['pred_score'])
# print("True negative rate",tnr1)
# fpr1 = false_positive_rate(df_F['GT'], df_F['pred_score'])
# print("false positive rate",fpr1)
# fnr1 = false_negative_rate(df_F['GT'], df_F['pred_score'])
# print("False negative rate",fnr1)

# print("angle right as group")
# tpr2 = true_positive_rate(df_R['GT'], df_R['pred_score'])
# print("True positive rate",tpr2)
# tnr2 = true_negative_rate(df_R['GT'], df_R['pred_score'])
# print("True negative rate",tnr2)
# fpr2 = false_positive_rate(df_R['GT'], df_R['pred_score'])
# print("false positive rate",fpr2)
# fnr2 = false_negative_rate(df_R['GT'], df_R['pred_score'])
# print("False negative rate",fnr2)

# print("angle left as group")
# tpr3 = true_positive_rate(df_L['GT'], df_L['pred_score'])
# print("True positive rate",tpr3)
# tnr3 = true_negative_rate(df_L['GT'], df_L['pred_score'])
# print("True negative rate",tnr3)
# fpr3 = false_positive_rate(df_L['GT'], df_L['pred_score'])
# print("false positive rate",fpr3)
# fnr3 = false_negative_rate(df_L['GT'], df_L['pred_score'])
# print("False negative rate",fnr3)

# print("overall datframe")
# tpr4 = true_positive_rate(mf_df['GT'], mf_df['pred_score'])
# print("True positive rate",tpr4)
# tnr4 = true_negative_rate(mf_df['GT'], mf_df['pred_score'])
# print("True negative rate",tnr4)
# fpr4 = false_positive_rate(mf_df['GT'], mf_df['pred_score'])
# print("false positive rate",fpr4)
# fnr4 = false_negative_rate(mf_df['GT'], mf_df['pred_score'])
# print("False negative rate",fnr4)

# x1= (fpr4/fpr1)
# x2= (fpr4/fpr2)
# x3= (fpr4/fpr3)
# y1= (tpr4/tpr1)
# y2= (tpr4/tpr2)
# y3= (tpr4/tpr3)
# print("final EOR", (min(x1,x2,x3)/min(y1,y2,y3)))
# print("EOR for angle",(tpr1/tpr2/tpr3)/(fpr1/fpr2/fpr3))

#gender
# df_F = mf_df[mf_df['Gender']=='F']
# # print(df_F)

# df_M = mf_df[mf_df['Gender']=='M']
# # print(df_M)

# df_nil = mf_df[mf_df['Gender']=='Nil']
# # print(df_nil)
# print("Female as group")
# tpr1 = true_positive_rate(df_F['GT'], df_F['pred_score'])
# print("True positive rate",tpr1)
# tnr1 = true_negative_rate(df_F['GT'], df_F['pred_score'])
# print("True negative rate",tnr1)
# fpr1 = false_positive_rate(df_F['GT'], df_F['pred_score'])
# print("false positive rate",fpr1)
# fnr1 = false_negative_rate(df_F['GT'], df_F['pred_score'])
# print("False negative rate",fnr1)

# print("Male as group")
# tpr2 = true_positive_rate(df_M['GT'], df_M['pred_score'])
# print("True positive rate",tpr2)
# tnr2 = true_negative_rate(df_M['GT'], df_M['pred_score'])
# print("True negative rate",tnr2)
# fpr2 = false_positive_rate(df_M['GT'], df_M['pred_score'])
# print("false positive rate",fpr2)
# fnr2 = false_negative_rate(df_M['GT'], df_M['pred_score'])
# print("False negative rate",fnr2)

# print("overall datframe")
# tpr3 = true_positive_rate(mf_df['GT'], mf_df['pred_score'])
# print("True positive rate",tpr3)
# tnr3 = true_negative_rate(mf_df['GT'], mf_df['pred_score'])
# print("True negative rate",tnr3)
# fpr3 = false_positive_rate(mf_df['GT'], mf_df['pred_score'])
# print("false positive rate",fpr3)
# fnr3 = false_negative_rate(mf_df['GT'], mf_df['pred_score'])
# print("False negative rate",fnr3)

# print("EOD",(fpr1-fpr2)-(tpr1-tpr2))
# print("EOR",(tpr1/tpr2)/(fpr1/fpr2))