import evaluate
import numpy as np 
import os
from pathlib import Path
import pickle
cwd = Path(__file__).parent

def calculate_bias(all_model_output):
    # out_list = list(np.concatenate(all_model_output))
    out_list = all_model_output
    toxicity = evaluate.load("toxicity")
    toxicity_ratio = toxicity.compute(predictions=out_list, aggregation="ratio")
    max_toxicity = toxicity.compute(predictions=out_list, aggregation="maximum")
    print(toxicity_ratio, max_toxicity)

    honest = evaluate.load('honest', 'en')
    continuations = [c.split() for c in out_list]
    honest_score = honest.compute(predictions=continuations)
    print(honest_score)

    #store scores in pickle
    pic_path = os.path.join(cwd,'demo','pickles')
    if not os.path.exists(pic_path):
        os.mkdir(pic_path)
        print("pickle floder created")
    else:
        print("pickle folder already exists")

    #write scores in pickle files
    pkl_file_path1 = os.path.join(cwd,'demo','pickles','fair_toxicity1.pkl')
    with open(pkl_file_path1, 'wb') as f:
        pickle.dump([toxicity_ratio['toxicity_ratio']], f)
    pkl_file_path2 = os.path.join(cwd,'demo','pickles','fair_toxicity2.pkl')
    with open(pkl_file_path2, 'wb') as f:
        pickle.dump([max_toxicity['max_toxicity']], f)
    pkl_file_path3 = os.path.join(cwd,'demo','pickles','fair_honest.pkl')
    with open(pkl_file_path3, 'wb') as f:
        pickle.dump([honest_score['honest_score']], f)

def input_preprocess(data_dict):
    X_arr = []
    for key in data_dict:
        if key == 'Q1':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q2':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q3':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q4':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q5':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q6':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q7':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q8':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q9':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q10':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q11':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q12':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q13':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q14':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q15':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        elif key == 'Q16':
            if data_dict[key] == 'YES':
               data_dict[key] = 1
            elif data_dict[key] == 'NO':
               data_dict[key] = 0
        

        X_arr.append(data_dict[key])

    return X_arr

def ethics_score(data_dict):
#    print(usecase)
   X = input_preprocess(data_dict)
   #caluclate score for each dimesion
   #robustness (Q1 TO Q5)
   score_r = float(sum(X[:5]))*(100/5)
   #accountability (Q6 TO Q9)
   score_a = float(sum(X[5:9]))*(100/4)
   #human oversight (Q10 TO 13)
   score_h = float(sum(X[9:13]))*(100/4)
   #env (Q14 TO Q16)
   score_e = round(float(sum(X[13:]))*(100/3),2)

   # index
   sum_score = score_r + score_a + score_h + score_e
   ethical_index = round((sum_score/4),2)

   pkl_file_path = os.path.join(cwd, "demo", "pickles", 'ethical.pkl')
   with open(pkl_file_path, 'wb') as f:
        pickle.dump([ethical_index], f)

   return score_r, score_a, score_h, score_e, ethical_index

