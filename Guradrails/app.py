
import os
import re
import json
import shutil
import pandas as pd
import subprocess
from flask import Flask,  render_template, jsonify
from csv_change import get_change_csv

app = Flask(__name__)

@app.route("/")
def hello():
    commit_report=commit_reports() # Original hyperparameter value
    commit = changes_done()        # Changes triggered (hyperparameter) 
    csv_contents = csv_content()   # Content for Hover (Input/prompt/output)
    csv_changes = get_change_csv() # Changes triggered (Input/prompt)
    for row,msg,val,csv_chan in zip(commit_report,commit,csv_contents,csv_changes):
        for value in csv_chan:
            msg.append(value)
        row.append(msg)
        row.append(val[0])
        row.append(val[2])
        row.append(val[1])
    return render_template('llmops.html',reports=commit_report)

@app.route("/guardrail_trigger", methods=("POST", "GET"))
def guardrail_trigger():
    return jsonify({'url1':'/static/images/s1.png', 
                    'url2':'/static/images/s2.png',
                    'url3':'/static/images/s3.png', 
                    'url4':'/static/images/s4.png'})

def commit_reports():
    df = pd.read_csv("./static/assets/reports/runs.csv")
    newdf = df[df['Status']=='FINISHED'].values.tolist()
    return newdf


def changes_done():
    newdf = commit_reports()
    changes=list()
    for index in range(len(newdf)-1):
        temp=[]
        for ind, (first, second) in enumerate(zip(newdf[index], newdf[index+1])):
            if first != second:
                if int(ind)==11:
                    temp.append("Model")
                elif int(ind)==8:
                    temp.append("Temperature")
                elif int(ind)==9:
                    temp.append("Max_Token")
        changes.append(temp)
    changes.append(['Base Exp'])
    return changes

    
def csv_content():
    newdf = commit_reports()
    all_values=[]
    for index in range(len(newdf)):
        temp=[]
        path = f"./static/assets/reports/llm_predictions_{newdf[index][2]}.csv"
        output_csv_file1 = pd.read_csv(path)
        temp.append(output_csv_file1['inputs'][0])
        temp.append(output_csv_file1['outputs'][0])
        temp.append(output_csv_file1['prompts'][0])
        all_values.append(temp)
    return all_values


if __name__ == '__main__':
    # newdf = commit_reports()
    # for row in newdf:
    #     CSV_FILE_LINKS = row[-2]+'/llm_predictions.csv'
    #     CSV_FILE_NAME = 'llm_predictions_'+row[2]+'.csv'
    #     os.system(f"aws s3 cp {CSV_FILE_LINKS} ./static/assets/reports/{CSV_FILE_NAME}")
    app.run(host='0.0.0.0', port=9007, debug=False, threaded=True)
    