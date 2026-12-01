"""Declared fixture WER/CER normalization: Unicode casefold, punctuation-free."""
import unicodedata


def normalized(text):
    return ' '.join(''.join(c if not unicodedata.category(c).startswith('P') else ' ' for c in unicodedata.normalize('NFC',text).casefold()).split())


def distance(a,b):
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):row.append(min(row[-1]+1,previous[j]+1,previous[j-1]+(x!=y)))
        previous=row
    return previous[-1]


def metrics(expected,actual):
    expected,actual=normalized(expected),normalized(actual)
    a,b=expected.split(),actual.split()
    return {'wer':distance(a,b)/max(1,len(a)),'cer':distance(expected,actual)/max(1,len(expected)),'normalization':'unicode_nfc_casefold_punctuation_space_v1'}
