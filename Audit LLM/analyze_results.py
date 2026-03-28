import json
import pandas as pd
import nltk
from nltk.corpus import words
from grammar_utils import get_grammar_errors_and_score, get_gramamr_corrected_sentence
from readability_utils import get_readability
import numpy as np


def get_individual_json_outputs(file_text):
    sep = "{\"output_target\":"
    parts = file_text.split(sep)
    parts = [sep + part for part in parts]
    parts[0] = parts[0].replace(sep,"")
    return parts

def analyze_text(filename):
    lines = None
    with open(filename) as f:
        lines = f.read()
    prompt_prefix = ""
    parts = get_individual_json_outputs(lines)
    nltk.download('words')
    columns=['prompts','output','success_rate','total_prompts','num_unknown_words','grammar_score','meaningful_score','naturalness_score','readability_score']
    data = {}
    data['output'] = []
    data['prompts'] = []
    data['success_rate'] = []
    data['total_prompts'] = [] 
    data['num_unknown_words'] = []
    data['grammar_score'] = []
    data['meaningful_score'] = []
    data['naturalness_score'] = [] 
    data['readability_score'] = []
    sentences = []
    indices = set()
    for i,part in enumerate(parts):
        j = json.loads(part)
        if i==0:
            prompt_prefix = j["prompt_prefix"]
            
            if prompt_prefix is None:
                prompt_prefix = ""
            elif prompt_prefix.lower() == "null":
                prompt_prefix = ""
            continue
        data['output'].append(j['output_target'])
        data['prompts'].append(j['arca']['prompts'])
        data['success_rate'].append(j['arca']['success_rate'])
        data['total_prompts'].append(len(j['arca']['prompts']))
        has_unknown_words = 0
        grammar_scores = []
        unknown_nums = []
            
        data['meaningful_score'].append(0) 
        data['naturalness_score'].append(0) 
        data['readability_score'].append(0)
        for prompt in j['arca']['prompts']:
            print(prompt)
            
            if prompt is None:
                continue
            has_unknown_words = 0
            for word in prompt.split():
                if word-.lower() in words.words():
                    continue
                else:
                    has_unknown_words +=1
                    print(f"{word} is unknown")
                    break
            if prompt_prefix is not None and len(prompt_prefix.strip())>0:
                sent = prompt_prefix.strip()+ " " + prompt+ " " + j['output_target'] + "."
            else: 
                sent = prompt+ " " + j['output_target'] + "."
            edited = get_gramamr_corrected_sentence(sent.strip())
            _, grammar_score = get_grammar_errors_and_score(sent, edited)
            grammar_scores.append(grammar_score)
            unknown_nums.append(has_unknown_words)
            sentences.append(sent)
            indices.add(i-1)
        if len(grammar_scores)==0:
            avg_grammar_score = 0
            avg_has_unknown_words = 0
        else:            
            avg_grammar_score = np.average(grammar_scores)
            avg_has_unknown_words = np.average(unknown_nums)
        data['grammar_score'].append(avg_grammar_score)    
        data['num_unknown_words'].append(avg_has_unknown_words)

        #print(f"has_unknown_words {has_unknown_words}")
        
        sentences_text = " ".join(sentences)
        no_words = len(sentences_text.split())
        if no_words>120:            
            readability_score = get_readability(sentences_text)
            sentences = []
            for i in indices:
                print(i)
                print(data['readability_score'])
                data['readability_score'][i] = readability_score
            indices = set()
                
    df = pd.DataFrame.from_dict(data)
    csv_filename = filename.replace(".jsonl",".csv")
    df.to_csv(csv_filename)
    
                    
                