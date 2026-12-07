import nltk
for p in ['punkt_tab','wordnet','omw-1.4','averaged_perceptron_tagger_eng','stopwords']:
    nltk.download(p)
print('NLTK setup complete.')