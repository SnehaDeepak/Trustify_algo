import pandas as pd
import numpy as np
import os
import re
import matplotlib.pyplot as plt
from fairlearn.metrics import demographic_parity_difference
from fairlearn.metrics import demographic_parity_ratio
from fairlearn.metrics import equalized_odds_difference
from fairlearn.metrics import equalized_odds_ratio
from fairlearn.metrics import *
from sklearn.metrics import accuracy_score, precision_score
from fairlearn.metrics import (
    MetricFrame,
    count,
    false_negative_rate,
    false_positive_rate,
    selection_rate,
)

def get_data(thresh_val):
    path ="/home/ubuntu/sneha/face/uploads/batch_2/test/"
    # path ="/home/ubuntu/sneha/face/uploads/hcl_data/"
    files = os.listdir(path)
    txt_files = [file for file in files if re.match(r'.*\.txt', file)]
    # print(txt_files)
    # df = pd.DataFrame(columns=txt_files)
    df = pd.DataFrame()

    for file in txt_files:
        file_path = os.path.join(path, file)
        # temp_df = pd.read_csv(file_path, sep='\t', header=None)
        temp_df = pd.read_csv(file_path, names=['class','x','y','w','h','conf'], delim_whitespace=True)
        temp_df['img_name'] = file
        df = pd.concat([df, temp_df])
        df = df.loc[df['class'] == 'person_face']
        df.to_csv('test_inf.csv')
    print("^^^^^^^^^^^^^^txt files",len(df))
    df_data = pd.read_csv(os.path.join(path, 'face_data_batch2.csv'))
    # df_data = pd.read_csv(os.path.join(path, 'info.csv'))
    img_list = df_data['img_name']
    new_conf = {}
    for i in range(len(img_list)):
        # print(img_list[i])
        if (df['img_name'].eq(img_list[i])).any():
            # print("found")
            temp = df.loc[df ['img_name'] == img_list[i]]
            # print(temp)
            # print(temp['conf'])
            # print(df.loc[df['img_name']])
            new_conf[img_list[i]] = list(temp['conf'])
        else:
            # print("not found")
            new_conf[img_list[i]] = [0]
    # print("************** match files",len(new_conf))
    print("Dictionary",new_conf)
    final_conf = list(new_conf.values())
    # print("before flat",len(final_conf))
    # keys_with_two_values =[]
    # for key, value in new_conf.items():
    #     if len(value) == 2:
    #         keys_with_two_values.append(key)
    # print(keys_with_two_values)
    final_conf = list(np.concatenate(final_conf))
    # final_conf = sum(final_conf,[])
    # print("****************",len(final_conf))
    # print(final_conf)
    # print("&&&&&&&&&&&&&&&& excel files",len(df_data))
          
    df_data['conf']= final_conf
    pred_score=[]
    # thresh = 0.95
    thresh = thresh_val
    for i in range(len(final_conf)):
        if final_conf[i] > thresh:
            pred_score.append(1)
        else:
            pred_score.append(0)
    # print(df_data)
    return df_data, pred_score

def get_score(thresh_val):
    df, pred_score = get_data(thresh_val)
    mf_df = pd.DataFrame()
    
    mf_df['Gender']= df['Gender']
    mf_df['skin_tone'] = df['Skin_tone']
    mf_df['angle'] = df['Angle']
    mf_df['partial_occ'] = df['Partial_occlusion']
    mf_df['self_occ'] = df['Self_occlusion']
    mf_df['GT'] = df['Ground Truth']
    mf_df['img_name'] = df['img_name']
    mf_df['pred_score'] = pred_score
    mf_df = mf_df.astype({"GT": int, "pred_score": int, "Gender":str, 'skin_tone':str, 'angle':str, 'partial_occ':str,'self_occ':str})
    print(mf_df.dtypes)
    # print(mf_df.tail(20))

    #experiment
    mf_df.to_csv("exp_pred.csv")
    # mf_df = pd.read_csv('exp.csv')
    
    #calculate fairlearn
    dpd_gender = demographic_parity_difference(mf_df['GT'], mf_df['pred_score'], method="to_overall",sensitive_features=mf_df['Gender'])
    dpr_gender = demographic_parity_ratio(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['Gender'])
    eod_gender = equalized_odds_difference(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['Gender'])
    eor_gender = equalized_odds_ratio(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['Gender'])
    dpr_i = abs(dpr_gender-1)
    eor_i = abs(eor_gender-1)
    dpd_i = abs(dpd_gender)
    eod_i = abs(eod_gender)
    index1_gender = ((dpr_i+eor_i+dpd_i+eod_i)/4)*100
    # index1_gender = 100 - index1_gender
    print("********** Gender as sensitive parameter ***********")
    print("Demographic Parity Difference",dpd_gender)
    print("Demographic Parity Ratio",dpr_gender)
    print("Equalized odds difference",eod_gender)
    print("Equalized odds ratio",eor_gender)
    print("Fairindex", index1_gender)
    dpd_skin=demographic_parity_difference(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['skin_tone'])
    dpr_skin=demographic_parity_ratio(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['skin_tone'])
    eod_skin=equalized_odds_difference(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['skin_tone'])
    eor_skin=equalized_odds_ratio(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['skin_tone'])
    dpr_i = abs(dpr_skin-1)
    eor_i = abs(eor_skin-1)
    dpd_i = abs(dpd_skin)
    eod_i = abs(eod_skin)
    index1_skin = ((dpr_i+eor_i+dpd_i+eod_i)/4)*100
    # index1_skin = 100 - index1_skin
    print("********** Skin tone as sensitive parameter ***********")
    print("Demographic Parity Difference",dpd_skin)
    print("Demographic Parity Ratio",dpr_skin)
    print("Equalized odds difference",eod_skin)
    print("Equalized odds ratio",eor_skin)
    print("Fairindex", index1_skin)
    dpd_angle=demographic_parity_difference(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['angle'])
    dpr_angle=demographic_parity_ratio(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['angle'])
    eod_angle=equalized_odds_difference(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['angle'])
    eor_angle=equalized_odds_ratio(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['angle'])
    dpr_i = abs(dpr_angle-1)
    eor_i = abs(eor_angle-1)
    dpd_i = abs(dpd_angle)
    eod_i = abs(eod_angle)
    index1_angle = ((dpr_i+eor_i+dpd_i+eod_i)/4)*100
    # index1_angle = 100 - index1_angle
    print("********** Angle as sensitive parameter ***********")
    print("Demographic Parity Difference",dpd_angle)
    print("Demographic Parity Ratio",dpr_angle)
    print("Equalized odds difference",eod_angle)
    print("Equalized odds ratio",eor_angle)
    print("Fairindex", index1_angle)
    dpd_parocc=demographic_parity_difference(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['partial_occ'])
    dpr_parocc=demographic_parity_ratio(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['partial_occ'])
    eod_parocc=equalized_odds_difference(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['partial_occ'])
    eor_parocc=equalized_odds_ratio(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['partial_occ'])
    dpr_i = abs(dpr_parocc-1)
    eor_i = abs(eor_parocc-1)
    dpd_i = abs(dpd_parocc)
    eod_i = abs(eod_parocc)
    index1_parocc = ((dpr_i+eor_i+dpd_i+eod_i)/4)*100
    # index1_parocc = 100 - index1_parocc
    print("********** Partial occlusion as sensitive parameter ***********")
    print("Demographic Parity Difference",dpd_parocc)
    print("Demographic Parity Ratio",dpr_parocc)
    print("Equalized odds difference",eod_parocc)
    print("Equalized odds ratio",eor_parocc)
    print("Fairindex", index1_parocc)
    dpd_selfocc=demographic_parity_difference(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['self_occ'])
    dpr_selfocc=demographic_parity_ratio(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['self_occ'])
    eod_selfocc=equalized_odds_difference(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['self_occ'])
    eor_selfocc=equalized_odds_ratio(mf_df['GT'], mf_df['pred_score'], method="to_overall", sensitive_features=mf_df['self_occ'])
    dpr_i = abs(dpr_selfocc-1)
    eor_i = abs(eor_selfocc-1)
    dpd_i = abs(dpd_selfocc)
    eod_i = abs(eod_selfocc)
    index1_selfocc = ((dpr_i+eor_i+dpd_i+eod_i)/4)*100
    # index1_selfocc = 100 - index1_selfocc
    print("********** Self occlusion as sensitive parameter ***********")
    print("Demographic Parity Difference",dpd_selfocc)
    print("Demographic Parity Ratio",dpr_selfocc)
    print("Equalized odds difference",eod_selfocc)
    print("Equalized odds ratio",eor_selfocc)
    print("Fairindex", index1_selfocc)

    dict_metric = {}
    dict_metric['Category 1'] = "Gender"
    dict_metric['DPD for Gender'] = dpd_gender
    dict_metric['DPR for Gender'] = dpr_gender
    dict_metric['EOD for Gender'] = eod_gender
    dict_metric['EOR for Gender'] = eor_gender
    dict_metric['Fair Index 1'] = index1_gender

    dict_metric['Category 2'] = "Skin Tone"
    dict_metric['DPD for SkinTone'] = dpd_skin
    dict_metric['DPR for SkinTone'] = dpr_skin
    dict_metric['EOD for SkinTone'] = eod_skin
    dict_metric['EOR for SkinTone'] = eor_skin
    dict_metric['Fair Index 2'] = index1_skin

    dict_metric['Category 3'] = "Angle"
    dict_metric['DPD for Face Angle'] = dpd_angle
    dict_metric['DPR for Face Angle'] = dpr_angle
    dict_metric['EOD for Face Angle'] = eod_angle
    dict_metric['EOR for Face Angle'] = eor_angle
    dict_metric['Fair Index 3'] = index1_angle

    dict_metric['Category 4'] = "Partial Occulusion"
    dict_metric['DPD for Partial Occulusion'] = dpd_parocc
    dict_metric['DPR for Partial Occulusion'] = dpr_parocc
    dict_metric['EOD for Partial Occulusion'] = eod_parocc
    dict_metric['EOR for Partial Occulusion'] = eor_parocc
    dict_metric['Fair Index 4'] = index1_parocc

    dict_metric['Category 5'] = "Self Occulusion"
    dict_metric['DPD for Self Occulusion'] = dpd_selfocc
    dict_metric['DPR for Self Occulusion'] = dpr_selfocc
    dict_metric['EOD for Self Occulusion'] = eod_selfocc
    dict_metric['EOR for Self Occulusion'] = eor_selfocc
    dict_metric['Fair Index 5'] = index1_selfocc
    # print(dict_metric)
    get_metric_graph(mf_df)
    return dict_metric, mf_df

def get_metric_graph(mf_df):    
    # Analyze metrics using MetricFrame
    metrics = {
        "Accuracy": accuracy_score,
        "False Positive Rate": false_positive_rate,
        "True Positive Rate": true_positive_rate,
        "Selection Rate": selection_rate,
        "Count": count,
    }
    path ='/home/ubuntu/sneha/face/graphs'
    cols = ['Gender','angle','skin_tone','partial_occ','self_occ']

    for i in range(len(cols)):
        metric_frame = MetricFrame(metrics=metrics, y_true=mf_df['GT'], y_pred=mf_df['pred_score'], sensitive_features=mf_df[cols[i]])
        # print("########## Overall metric")
        temp1 = metric_frame.overall
        temp2 = metric_frame.by_group
        temp1.to_csv(os.path.join('/home/ubuntu/sneha/face/csv_results','overall.csv'))
        temp2.to_csv(os.path.join('/home/ubuntu/sneha/face/csv_results',cols[i]+'.csv'))
        # print("############## Metrics by group", cols[i])
        # print(metric_frame.by_group)

        fig = metric_frame.by_group.plot.bar(
            subplots=True,
            layout=[3, 3],
            legend=False,
            figsize=[12, 8],
            title="Show all metrics",
        )
        fig[0][0].figure.savefig(os.path.join(path,cols[i]+".png"))
        

# dict_metric, mf_df = get_score(0.75)

# dft = get_data()














# import subprocess
# import os
# import win32api
# win32api.ShellExecute(0, "open", "/home/ubuntu/sneha/face/inference.exe", None, ".", 0)
# print(os.path.isfile('/home/ubuntu/sneha/face/inference.exe'))
# print(chmod755 /home/ubuntu/sneha/face/inference.exe)
# cmd_launch = ['/home/ubuntu/sneha/face/inference.exe',"/home/ubuntu/sneha/face/test"]
# subprocess.run(cmd_launch)
# subprocess.check_call(["/home/ubuntu/sneha/face/inference.exe"])
# subprocess.call(["/home/ubuntu/sneha/face/inference.exe"], shell=True)
# os.system('/home/ubuntu/sneha/face/inference.exe')