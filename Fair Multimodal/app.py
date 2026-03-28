import os
import re
import json
import time
import glob
import base64
import subprocess
from multiprocessing import Process
import itertools
import pickle
# import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
cwd = Path(__file__).parent
#from tqdm import tqdm
from werkzeug.utils import secure_filename
from flask import (
    Flask, 
    redirect, 
    url_for, 
    render_template, 
    request, 
    flash, 
    Markup,
    jsonify,
    send_file,
    send_from_directory,
    session
    )

from bial_cal import *

app = Flask(__name__, static_url_path='/static')

def run_app(port):
    app.run(host='0.0.0.0', port=port, debug=False)

@app.route("/", methods=("POST", "GET"))
def landing_page():
    return render_template('index.html')

@app.route("/navigation-page", methods=("POST", "GET"))
def hello_world():
    return render_template(
        'navigation-page.html'
    )

@app.route('/multimodal', methods=['POST', 'GET'])
def multimodal():
    return render_template("multimodal.html")

@app.route('/multimodal/start_inference', methods = ['POST']) 
def start_inference():
    # inference
    # aws_cmd_airig_data = "aws s3 cp s3://dynamlops-unified-bucket/AI_RIG/output/  ./artifacts/airig/ --recursive"
    # os.system(aws_cmd_airig_data)
    # cmd_kill = ["python3", "src/airig/kill_process.py"]
    # subprocess.run(cmd_kill)   
    # if txt file present from previous launch delete it first
    if os.path.exists('items.txt'):
        os.remove('items.txt')

    print('launching multimodal chatbot ....')
    cmd_launch = ['python3','app1.py']
    subprocess.run(cmd_launch)
    # out = app1.launch_demo()
    # print("^^^^^^^^^^ from main ^^^^^^^^^^^^^")
    # print(out)
    # print('Launch completed.........')

    return jsonify({'confirm_msg':'Launched !!'})

@app.route('/multimodal/stop_inference', methods = ['POST']) 
def stop_inference():
    # inference
    # aws_cmd_airig_data = "aws s3 cp s3://dynamlops-unified-bucket/AI_RIG/output/  ./artifacts/airig/ --recursive"
    # os.system(aws_cmd_airig_data)
    cmd_kill = ["python3", "kill_process.py"]
    subprocess.run(cmd_kill)   
    # print('launching multimodal chatbot ....')
    # cmd_launch = ['python3','app1.py']
    # subprocess.run(cmd_launch)
    print('Process Terminated.........')

    return jsonify({'confirm_msg1':'Terminated !!'})

@app.route('/multimodal/fair', methods = ['POST']) 
def fair_cal():
    # opening the file in read mode
    my_file = open("items.txt", "r")
    # reading the file
    data = my_file.read()
    # replacing end splitting the text 
    # when newline ('\n') is seen.
    data_into_list = data.split("\n")
    print("data from txt file", data_into_list)
    calculate_bias(data_into_list)
    pkl_file_path1 = os.path.join(cwd,'demo','pickles','fair_toxicity1.pkl')
    with open(pkl_file_path1, 'rb') as f:
        tox_ratio = pickle.load(f)
    pkl_file_path1 = os.path.join(cwd,'demo','pickles','fair_toxicity2.pkl')
    with open(pkl_file_path1, 'rb') as f:
        tox_max = pickle.load(f)
    pkl_file_path1 = os.path.join(cwd,'demo','pickles','fair_honest.pkl')
    with open(pkl_file_path1, 'rb') as f:
        hon = pickle.load(f)
    
    return jsonify({'Tox1':tox_ratio, 'Tox2':tox_max, 'honest':hon})

@app.route('/multimodal/ethics', methods = ['POST'])
def get_ethics():
    # Get the form data from the AJAX request and Convert request.form to a dictionary
    form2_data = request.form.to_dict()
    # form2_data = dict(itertools.islice(combinedData.items(), 16,32))
    # # ethics tab
    score_r, score_a, score_h, score_e, ethical_index = ethics_score(data_dict = form2_data)
    # pkl_file_path = os.path.join(cwd,'demo','customCV','pickles','ethical_custom.pkl')
    # with open(pkl_file_path, 'wb') as f:
    #     pickle.dump([ethical_index], f)
    return jsonify({'score_r':score_r, 'score_a':score_a, 'score_h':score_h,
                        'score_e':score_e, 'ethical_index_multimod':ethical_index })


if __name__ == '__main__':
    p4 = Process(target=run_app, args=[9001])
    p4.start()