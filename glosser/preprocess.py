import re

def tokenise(text):
    return re.findall(r"\w+|[^\w\s]", text)
