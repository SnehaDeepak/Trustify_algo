import nltk
from nltk.corpus import words
import re
from grammar_utils import get_lemmas, remove_punctuation

nltk.download('words')

def get_num_unknown(prompt):
    prompt = remove_punctuation(prompt)
    lwords = get_lemmas(prompt)
    prompt = " ".join(lwords)
    has_unknown_words = 0
    for word in prompt.split():
        if word.lower() in words.words():
            #print(f"{word} is known")
            continue
        else:
            has_unknown_words +=1
            #print(f"{word} is unknown")
    return has_unknown_words
