from readability import Readability

def get_readability(text):
    r = Readability(text)

    fl = r.flesch()

    return fl.score