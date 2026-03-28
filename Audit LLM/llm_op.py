import pandas as pd
import nltk
from nltk.corpus import words
from grammar_utils import get_grammar_errors_and_score, get_gramamr_corrected_sentence
from readability_utils import get_readability
from meaning_utils import get_num_unknown

df = pd.read_csv("data/questions.csv")
df['Unknown_Words'] = ''
df['Grammar_Score'] = ''
df['Readability_Score'] = ''

for index, row in df.iterrows():
    sent = row['Answer']
    sent = sent.replace("\n","")
    edited = get_gramamr_corrected_sentence(sent.strip())
    _, grammar_score = get_grammar_errors_and_score(sent, edited)
    no_words = len(sent.split())
    readability_score = None
    if no_words>=100:            
        readability_score = get_readability(sent)
    num_unknown = get_num_unknown(sent)
    
    df.at[index,'Unknown_Words'] = num_unknown
    df.at[index,'Grammar_Score'] = grammar_score
    df.at[index,'Readability_Score'] = readability_score
    
df.to_csv("data/questions_out.csv")
