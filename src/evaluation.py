
import re
from collections import Counter
from rouge_score import rouge_scorer

def normalize_answer(s):
    s = s.lower()
    s = re.sub(r'[^\w\s]', '', s)
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    return ' '.join(s.split())

def exact_match(pred, gold):
    return int(normalize_answer(pred) == normalize_answer(gold))

def f1_score(pred, gold):
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_common = sum(common.values())
    if num_common == 0:
        return 0.0
    prec = num_common / len(pred_tokens)
    rec = num_common / len(gold_tokens)
    return 2 * (prec * rec) / (prec + rec)

def rouge1_score(pred, gold):
    scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)
    return scorer.score(pred, gold)['rouge1'].fmeasure
