import re
import spacy
from transformers import AutoTokenizer, T5ForConditionalGeneration

tokenizer = AutoTokenizer.from_pretrained("grammarly/coedit-large")
model = T5ForConditionalGeneration.from_pretrained("grammarly/coedit-large")

# Load the English language model in spaCy
nlp = spacy.load('en_core_web_sm')
def get_lemmas(text):

    # Tokenization
    doc = nlp(text)
    tokens = [token.text for token in doc]

    print("Tokens:", tokens)

    # Lemmatization with POS tagging
    lemmatized_tokens = [token.lemma_ if token.lemma_ != "-PRON-" else token.text for token in doc]
    return lemmatized_tokens

def remove_punctuation(test_str):
    test_str = re.sub(r'[^\w\s]', '', test_str)
    return test_str

def get_gramamr_corrected_sentence(ip_text):
    #ip_text = " I talked to the Marilyn."
    input_text = f'Fix grammatical errors in this sentence: {ip_text}'
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids
    outputs = model.generate(input_ids, max_length=256)
    edited_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return edited_text

def get_grammar_errors(input_text, reference):
    
    input_words = input_text.split()
    ref_words =reference.split()
    
    input_lemmas = get_lemmas(input_text)
    ref_lemmas = get_lemmas(reference)
    
    n = len(ref_words)
    m = len(input_words)
    addable_words = ["a", "is", "are", "to", "the", "an", "be", "I", "me", "did"]
    known_wrong_words = ["sucking"]
    i = 0
    j = 0
    res = []
    while i < n and j<m:
        #print(F"Indices i {i} j {j}")
        if len(ref_words[i].strip())<1:
            i += 1
            continue
        if len(input_words[j].strip())<1:
            j += 1
            continue
        if ref_words[i].lower() == input_words[j].lower():
            
            #print(f"Found match {ref_words[i]} {input_words[j]}")
            i += 1
            j += 1
        else:

            if ref_lemmas[i] == input_lemmas[j]:
                err = f"Changed {input_lemmas[j]} to {ref_words[i]}"
                res.append(err)
                #print(err)
                i += 1
                j += 1
                continue
            #print("here 0")
            if j<(m-1) and i<(n-1):  
                #print("here 1")
                if (ref_words[i].lower() == input_words[j + 1].lower()) and (ref_words[i + 1].lower() == input_words[j].lower()):
                    #print("here 2")
                    err = f"Swapped {ref_words[i]} and {ref_words[i + 1]}"
                    #print(err)
                    res.append(err)
                    i += 2
                    j += 2
                    continue
                if (ref_lemmas[i] == input_lemmas[j + 1]) and (ref_lemmas[i + 1] == input_lemmas[j]):
                    err = f"Swapped {ref_words[i]} and {ref_words[i + 1]} and changed lemma"
                    res.append(err)
                    #print(err)
                    res.append(err)
                    i += 2
                    j += 2
                    continue

            if j<(m-1) and i <(n-1) and (ref_words[i + 1].lower() == input_words[j+1].lower()):
                err = f"Swapped {input_words[j]} with {ref_words[i]}"
                res.append(err)
                i += 1
                j += 1
                continue
            elif j<(m-1) and i <(n-1) and (ref_lemmas[i + 1] == input_lemmas[j+1].lower()):
                err = f"Swapped {input_words[j]} with {ref_words[i]}"
                res.append(err)
                i += 1
                j += 1
                continue
            elif i <(n-1) and (ref_words[i + 1].lower() == input_words[j].lower()):
                if ref_words[i].lower() not in known_wrong_words:
                    err = f"Added {ref_words[i]}"
                    res.append(err)
                    i += 1
                    continue
                else:
                    i += 1
                    continue
            elif i <(n-1) and (ref_lemmas[i + 1] == input_lemmas[j]):
                if ref_words[i].lower() not in known_wrong_words:
                    err = f"Added {ref_words[i]}"
                    res.append(err)
                    i += 1
                    continue
                else:
                    i += 1
                    continue
            elif j < (m-1) and (ref_words[i].lower() == input_words[j + 1].lower()):
                    err = f"Removed {input_words[j]}"
                    res.append(err)
                    #print(err)
                    j += 1
                    continue
            elif  j < (m-1) and (ref_lemmas[i].lower() == input_lemmas[j].lower()):
                    err = f"Removed {input_words[j]}"
                    res.append(err)
                    #print(err)
                    j += 1
                    continue

            if ref_words[i].lower() not in known_wrong_words:
                err = f"Added {ref_words[i]}"
                res.append(err)
                #print(err)
                i += 1
            else:
                i += 1
                continue
    while i<n:
        if ref_words[i].lower() not in known_wrong_words:
            err = f"Added {ref_words[i]}"
            i += 1
            res.append(err)
        else:
            i += 1
            continue
            
    while j<m:
        err = f"Removed {input_words[j]}"
        j += 1
        res.append(err)
        
    return res

def get_grammar_errors_and_score(input_text, edited_text):
    input_text = remove_punctuation(input_text.strip())
    edited_text = remove_punctuation(edited_text.strip())

    grammar_errors = get_grammar_errors(input_text, edited_text)
    print(grammar_errors)
    input_words = input_text.split()
    grammar_score = 1 - (len(grammar_errors)/len(input_words))
    print(f"Grammar score: {grammar_score}")
    return grammar_errors, grammar_score

