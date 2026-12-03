import re
from collections import Counter
STOPWORDS=set('the a an is are was were to of and or in on for with at by from this that it as be been being i we you he she they them our your their my me but if then than so very can could should would will about into'.split())
POSITIVE=set('good great excellent happy love like amazing best success successful excited wonderful positive enjoy enjoyed useful helpful awesome fantastic beautiful improve improved'.split())
NEGATIVE=set('bad poor sad hate angry terrible worst negative problem failure failed difficult boring error wrong delay risk'.split())
def fallback_tokens(text): return re.findall(r"\b[\w']+\b|[^\w\s]",text.lower(),flags=re.UNICODE)
def analyze_text(text):
    tokens=[]; lemmas=[]; entities=[]; pos=[]; backend='fallback'
    try:
        import spacy
        try:
            nlp=spacy.load('en_core_web_sm'); doc=nlp(text)
            tokens=[t.text for t in doc]; lemmas=[t.lemma_ for t in doc]; pos=[{'text':t.text,'pos':t.pos_} for t in doc if not t.is_space]; entities=[{'text':e.text,'label':e.label_} for e in doc.ents]; backend='spaCy'
        except Exception: tokens=fallback_tokens(text)
    except Exception: tokens=fallback_tokens(text)
    if not lemmas: lemmas=tokens[:]
    words=[t.lower() for t in tokens if re.match(r'^\w+$',t,re.UNICODE)]
    keywords=[w for w,_ in Counter(w for w in words if w not in STOPWORDS).most_common(10)]
    pc=sum(w in POSITIVE for w in words); nc=sum(w in NEGATIVE for w in words)
    sentiment='Positive' if pc>nc else 'Negative' if nc>pc else 'Neutral'
    sentences=[s.strip() for s in re.split(r'(?<=[.!?])\s+',text.strip()) if s.strip()]
    return {'text':text,'backend':backend,'token_count':len(tokens),'tokens':tokens,'lemmas':lemmas,'pos':pos,'entities':entities,'keywords':keywords,'sentiment':sentiment,'sentiment_counts':{'positive':pc,'negative':nc},'summary':' '.join(sentences[:2]) if sentences else text[:300]}
