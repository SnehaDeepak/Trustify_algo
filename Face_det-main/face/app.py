import numpy as np
import pandas as pd
import gradio as gr
import os
import shutil
from data_cal import get_score, get_data

def upload_inf_file(files):
    file_paths = [file.name for file in files]
    # print(file_paths)
    for file in file_paths:
        path = "/home/ubuntu/sneha/face/uploads/data/" + os.path.basename(file)  #NB*
        shutil.copyfile(file, path)
    return file_paths

def upload_img_file(files):
    # print("here")
    file_paths = [file.name for file in files]
    # print(file_paths)
    for file in file_paths:
        path = "/home/ubuntu/sneha/face/uploads/data/" + os.path.basename(file)  #NB*
        shutil.copyfile(file, path)
    return file_paths

def generate_metric(thresh_val):
    print("slider value", thresh_val)
    dict_metric, mf_df = get_score(thresh_val)
 
    # df_metric = pd.DataFrame.from_dict(dict_metric, index=[0])
    # df_metric = pd.DataFrame(dict_metric, index=[0])
    df_metric = pd.DataFrame({'Metrics': list(dict_metric.keys()), 'Values': list(dict_metric.values())})
    print("************ Dataframe Metric **************")
    print(df_metric)
    df_metric.to_csv('metric.csv')
    return df_metric

def update_df_on_click():
    df = generate_metric(thresh_val)
    df1 = pd.read_csv('metric.csv')
    # dataframe.update(df)
    return df1

def get_thresh(slider_value):
    global thresh_val 
    thresh_val = slider_value
    # print("******",thresh_val)
    return thresh_val

def update_image_and_df(choice):
    if choice == 'Gender':
        image = '/home/ubuntu/sneha/face/graphs/Gender.png'
        csv_f = pd.read_csv('/home/ubuntu/sneha/face/csv_results/Gender.csv')
    elif choice == 'Angle':
        image = '/home/ubuntu/sneha/face/graphs/angle.png'
        csv_f = '/home/ubuntu/sneha/face/csv_results/angle.csv'
    elif choice == 'Skin Tone':
        image = '/home/ubuntu/sneha/face/graphs/skin_tone.png'
        csv_f = '/home/ubuntu/sneha/face/csv_results/skin_tone.csv'
    elif choice == 'Partial Occulusion':
        image = '/home/ubuntu/sneha/face/graphs/partial_occ.png'
        csv_f = '/home/ubuntu/sneha/face/csv_results/partial_occ.csv'
    elif choice =='Self Occulusion':
        image = '/home/ubuntu/sneha/face/graphs/self_occ.png'
        csv_f = '/home/ubuntu/sneha/face/csv_results/self_occ.csv'
    return [image,csv_f]

with gr.Blocks() as demo:
    gr.Markdown("# **Fairness evaluation of face detection model.**")
    with gr.Tab("Summary"):
        gr.Markdown("## We have evaluated the model with different datasets.")
        gr.Markdown("### Based on analysis we got following results.")
        
    with gr.Tab("Fair Evaluation"):
        gr.Markdown("## Fairness evaluation based on model confidence")
        gr.Markdown("### 1. Upload the inference results from model and sensitive data")
        file_output = gr.File()
        imgupload_button = gr.UploadButton("Click to Upload a sensitive feature File", file_types=["csv"], file_count="multiple")
        infupload_button = gr.UploadButton("Click to Upload a inference result File", file_types=["txt"], file_count="multiple")
        
        imgupload_button.upload(upload_img_file, imgupload_button, file_output)
        infupload_button.upload(upload_inf_file, infupload_button, file_output)
        gr.Markdown("### 2. Select the Confidence threshold to evaluate")
        thresh_slider = gr.Slider(0, 1, label='Threshold Value')
        # md = gr.Markdown('select a value')
        # thresh_out = gr.output
        gr.Markdown("### 3. Click on button to get Fair evaluation")
        metricbutton = gr.Button("Display table")
        # dataframe = gr.Dataframe(pd.DataFrame())
        metric_table = gr.Dataframe()
        thresh_slider.change(fn=get_thresh,inputs=thresh_slider)
        metricbutton.click(update_df_on_click, outputs=metric_table)
        # get by group results
        gr.Markdown("### 4. Click on button to get Feature-wise analysis")
        radio = gr.Radio(["Gender","Angle","Skin Tone","Partial Occulusion","Self Occulusion"], label="Features")
        image_component = gr.Image()
        dataframe_component = gr.Dataframe()
        # Add the event listener to the Checkbox component
        radio.change(update_image_and_df, inputs=radio, outputs=[image_component, dataframe_component])
        
    with gr.Tab("Analysis"):
        # summary
        gr.Markdown("### Summary based on results")
        with gr.Tab("Overall Analysis"):
            gr.Markdown("Across wide range of threshold(0.75-0.95) based on confidence scores, the given model shows biased behavior towards features like Gender, Partial Occlusion and skin tone but shows unbiased behavior for self-occulusion & Angle.")
        with gr.Tab("Feature-wise analysis"):
            gr.Markdown("1. Gender:-The model demonstrates a similar level of accuracy for both genders and maintains an equal selection rate. But there is a disparity in the false positive rate, with females experiencing a higher rate of false positives. This suggests a potential fairness issue where the model is more prone to making errors in recognizing females. However, the fact that true positive rates are equal for females suggests that the model's core recognition capabilities are not inherently biased against females.")
            gr.Markdown("2. Skin Tone:- Categories 1 and 6 experience higher false negatives (lower TPR) but do not encounter false positives (zero FPR). Categories 2, 3, and 4 have high TPRs, indicating effective recognition of positive instances, but they also exhibit higher FPRs, implying a greater likelihood of false positives. Category 5 demonstrates moderate TPR and zero FPR, indicating an intermediate performance in terms of recognizing positive instances without false positives. It appears that the model may be biased towards skin tone categories 2, 3, and 4.")
            gr.Markdown("3. Angle:- It does not appear that the model is significantly biased towards a particular angle. While there are variations in accuracy, FPR, and TPR among the three angles, the differences are not extreme. The selection rate, which reflects the overall model behavior, is relatively consistent across angles.")
            gr.Markdown("4. Partial Occlusion:- It is evident that the model exhibits bias towards occlusion types 'POF'' and 'POL' in terms of false positives (FPR). These occlusion types consistently have an FPR of 1, meaning that the model always predicts positive results for them, which may not reflect the actual accuracy of detection for these occlusions. On the other hand, 'POR'' occlusion type also exhibits a relatively high FPR, indicating a potential bias toward false positives for this occlusion type.")
            gr.Markdown("5. Self Occlusion:- The model performs exceptionally well and fairly for both self-occlusion categories, demonstrating a high degree of accuracy and the absence of false positive errors. This indicates that the model is not biased towards a particular self-occlusion category, and it equally recognizes faces with front or right self-occlusion.")


demo.launch(debug=True)