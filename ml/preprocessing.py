import re
from nltk.stem import SnowballStemmer

_STEMMER = SnowballStemmer('english')

def tokenize(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", text.lower())

def stem_tokens(text):
    return [_STEMMER.stem(t) for t in tokenize(text)]
