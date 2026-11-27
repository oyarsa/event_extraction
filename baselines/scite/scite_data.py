"""SCITE preprocessing, reproduced from Li et al.'s data_prep.ipynb (2019).

Pure Python: Keras' text_to_word_sequence is re-implemented (keras 2.2.4 semantics)
so no TensorFlow is needed.
"""

import re
import xml.dom.minidom
from collections import Counter

MAX_WLEN = 58
MAX_CLEN = 23
FILTERS = "!#$&*+.%/<=>?@[\\]^_`{|}~\t\n"
TAGS = ["e%d" % i for i in range(1, 12)]


def text_to_word_sequence(text, filters=FILTERS, lower=False, split=" "):
    if lower:
        text = text.lower()
    text = text.translate(str.maketrans({c: split for c in filters}))
    return [i for i in text.split(split) if i]


def parse(path):
    sentence, label, ids = [], [], []
    items = xml.dom.minidom.parse(path).documentElement.getElementsByTagName("item")
    for item in items:
        ids.append(item.getAttribute("id"))
        label.append(item.getAttribute("label"))
        sentence.append(item.getElementsByTagName("sentence")[0].childNodes[0].data)
    return sentence, label, ids


def delete(s):
    return re.sub(r"\((.*?)\)", "", s)


def sep_pm(ws, s):
    if s in [",", ":", ";", '"']:
        for _ in range(2):
            for i in range(len(ws)):
                if ws[i].endswith(s) and ws[i] != s:
                    ws[i] = ws[i][:-1]
                    ws.insert(i + 1, s)
    if s in ['"']:
        for _ in range(2):
            for i in range(len(ws)):
                if ws[i].startswith(s) and ws[i] != s:
                    ws[i] = ws[i][1:]
                    ws.insert(i, s)


def cut(s):
    ws = text_to_word_sequence(s)
    for p in [",", ":", ";", '"']:
        sep_pm(ws, p)
    return ws


def format_sentence(ws):
    return [i for i in ws if i not in TAGS]


def entity_spans(tagged_tokens):
    """Word lists for each entity eN, taken between the two eN markers."""
    spans, open_tag, words = {}, None, 0
    current = {}
    for tok in tagged_tokens:
        if tok in TAGS:
            if tok in current:
                spans[tok] = current.pop(tok)
            else:
                current[tok] = []
            continue
        for k in current:
            current[k].append(tok)
    return spans


def gold_triplets(label, tagged_tokens):
    """List of (cause_words, effect_words) for a Cause-Effect label."""
    if not label.startswith("Cause-Effect"):
        return []
    spans = entity_spans(tagged_tokens)
    pairs = re.findall(r"\((e\d+),(e\d+)\)", label)
    return [(spans[c], spans[e]) for c, e in pairs]


def build(corpus_dir):
    tr_s, tr_l, tr_id = parse(f"{corpus_dir}/train-corpus.xml")
    te_s, te_l, te_id = parse(f"{corpus_dir}/test-corpus.xml")
    tr_tagged = [cut(delete(s)) for s in tr_s]
    te_tagged = [cut(delete(s)) for s in te_s]
    tr_w = [format_sentence(t) for t in tr_tagged]
    te_w = [format_sentence(t) for t in te_tagged]

    counts = Counter()
    for sw in tr_w + te_w:
        counts.update(sw)
    vocab = sorted(counts, key=counts.get, reverse=True)
    word2index = {w: i for i, w in enumerate(vocab, 1)}

    ccounts = Counter()
    for sw in tr_w + te_w:
        ccounts.update(sum([list(w) for w in sw], []))
    c_vocab = sorted(ccounts, key=ccounts.get, reverse=True)
    char2index = {c: i for i, c in enumerate(c_vocab, 1)}

    test = []
    for sid, raw, lab, tagged, words in zip(te_id, te_s, te_l, te_tagged, te_w):
        test.append(
            {
                "id": sid,
                "raw": raw,
                "label": lab,
                "words": words,
                "gold": gold_triplets(lab, tagged),
            }
        )
    return word2index, char2index, test
