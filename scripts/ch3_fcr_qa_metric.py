# FCR extraction scored with Yang et al. (2022)'s released QA metric (qa/span/qa_span.py:
# SQuAD-style bag-of-tokens F1 per answer, string EM), applied to per-triple tagger output
# (cause and effect as two answers; also per relation). Usage: ch3_fcr_qa_metric.py PRED.conllu ...
import collections, sys
def read(p):
    out=[]
    for s in open(p).read().strip().split("\n\n"):
        rows=[l.split(" ") for l in s.split("\n")]
        rows=[r if len(r)>=3 else r+["O"] for r in rows]
        out.append(rows)
    return out
def f1(g,p):
    common=collections.Counter(g)&collections.Counter(p); n=sum(common.values())
    if not g or not p: return float(g==p)
    if n==0: return 0.0
    P=n/len(p); R=n/len(g); return 2*P*R/(P+R)
def span(rows,col,role): return [r[0] for r in rows if r[col].endswith(role)]
for path in sys.argv[1:]:
    items=read(path)
    a_f1=[];a_em=[];r_f1=[];r_em=[]
    for rows in items:
        fs=[];es=[]
        for role in ("Cause","Effect"):
            g=span(rows,1,role); p=span(rows,2,role)
            fs.append(f1(g,p)); es.append(float(g==p))
        a_f1+=fs; a_em+=es; r_f1.append(sum(fs)/2); r_em.append(float(all(es)))
    m=lambda x:100*sum(x)/len(x)
    print(f"{path.split('/ch3/')[1]}: per-answer F1 {m(a_f1):.2f} EM {m(a_em):.2f} | per-relation F1 {m(r_f1):.2f} EM(both) {m(r_em):.2f}")
