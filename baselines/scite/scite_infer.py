"""Run Li et al.'s released SCITE checkpoints (Keras 2.2.4) with a PyTorch
re-implementation of the forward pass. Weights are read as plain arrays with h5py;
no Keras code or serialised Python from the checkpoint is executed.

Usage: python scite_infer.py CORPUS_DIR CKPT_DIR OUT_DIR [--with-whitespace 0|1]
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scite_data as D  # noqa: E402
from tag2triplet import final_result  # noqa: E402  (original SCITE decoder)

TAGS = ["O", "B-C", "I-C", "B-E", "I-E", "B-CE", "I-CE"]


def flair_embeddings(sentences, with_whitespace, cache):
    if cache.exists():
        return np.load(cache, allow_pickle=False)
    from flair.data import Sentence
    from flair.embeddings import FlairEmbeddings, StackedEmbeddings

    fw = FlairEmbeddings("news-forward", with_whitespace=with_whitespace)
    bw = FlairEmbeddings("news-backward", with_whitespace=with_whitespace)
    stacked = StackedEmbeddings([fw, bw])
    out = np.zeros((len(sentences), D.MAX_WLEN, 4096), dtype=np.float32)
    for i, words in enumerate(sentences):
        s = Sentence(list(words))  # pre-tokenised: no re-tokenisation
        assert len(s) == len(words), (words, [t.text for t in s])
        stacked.embed(s)
        out[i, : len(words)] = torch.stack([t.embedding for t in s]).cpu().numpy()
    np.save(cache, out)
    return out


def load_weights(path):
    """Read every weight array; key = last two path parts, e.g. 'CRF/U:0'."""
    w = {}
    with h5py.File(path, "r") as f:
        g = f["model_weights"] if "model_weights" in f else f

        def grab(name, obj):
            if isinstance(obj, h5py.Dataset):
                parts = name.split("/")  # outer layer / inner layer / weight
                d = "forward/" if "forward" in parts[-2] else "backward/" if "backward" in parts[-2] else ""
                w[f"{parts[0]}/{d}{parts[-1]}"] = torch.from_numpy(np.asarray(obj))

        g.visititems(grab)
    return w


def hard_sigmoid(x):  # keras 2.2.4
    return torch.clamp(0.2 * x + 0.5, 0.0, 1.0)


def lstm(x, lengths, kernel, rec, bias, reverse):
    """Keras LSTM (gates i, f, c, o) over each sequence's real tokens only."""
    B, T, _ = x.shape
    units = rec.shape[0]
    out = torch.zeros(B, T, units)
    for b in range(B):
        n = int(lengths[b])
        h = torch.zeros(units)
        c = torch.zeros(units)
        steps = range(n - 1, -1, -1) if reverse else range(n)
        for t in steps:
            z = x[b, t] @ kernel + h @ rec + bias
            i = hard_sigmoid(z[:units])
            f = hard_sigmoid(z[units : 2 * units])
            g = torch.tanh(z[2 * units : 3 * units])
            o = hard_sigmoid(z[3 * units :])
            c = f * c + i * g
            h = o * torch.tanh(c)
            out[b, t] = h
    return out


def viterbi(e, U, b_start, b_end):
    """e: (n, K) emissions of the real tokens. Returns best tag sequence."""
    n = e.shape[0]
    e = e.clone()
    e[0] += b_start
    e[n - 1] += b_end
    score = e[0]
    back = []
    for t in range(1, n):
        cand = score[:, None] + U  # prev x next
        best, idx = cand.max(dim=0)
        back.append(idx)
        score = best + e[t]
    tags = [int(score.argmax())]
    for idx in reversed(back):
        tags.append(int(idx[tags[-1]]))
    return tags[::-1]


@torch.no_grad()
def predict(W, words_idx, chars_idx, flair, lengths):
    we = W["WE/embeddings:0"][words_idx]  # (B, T, 300)
    # char branch: mask inputs, conv1d 'same' (k=3), max over all MAX_CLEN positions
    ce = W["CHAR_EMB/embeddings:0"][chars_idx]  # (B, T, C, 30)
    cmask = (chars_idx != 0).float().unsqueeze(-1)
    ce = ce * cmask
    B, T, C, Dm = ce.shape
    k = W["CHAR_CNN/kernel:0"]  # (3, in, out)
    conv = torch.nn.functional.conv1d(
        ce.reshape(B * T, C, Dm).transpose(1, 2), k.permute(2, 1, 0), W["CHAR_CNN/bias:0"], padding=1
    ).transpose(1, 2)  # (B*T, C, 30)
    char_feat = conv.max(dim=1).values.reshape(B, T, -1)
    x = torch.cat([we, torch.from_numpy(flair), char_feat], dim=-1)  # 4426
    fwd = lstm(x, lengths, W["BiLSTM-1/forward/kernel:0"], W["BiLSTM-1/forward/recurrent_kernel:0"], W["BiLSTM-1/forward/bias:0"], False)
    bwd = lstm(x, lengths, W["BiLSTM-1/backward/kernel:0"], W["BiLSTM-1/backward/recurrent_kernel:0"], W["BiLSTM-1/backward/bias:0"], True)
    h = torch.cat([fwd, bwd], dim=-1)  # 512
    # multi-head self-attention (3 heads x 8), relu, no bias, key mask
    relu = torch.relu
    q, kk, v = (relu(h @ W[f"MHSA/MHSA_W{n}:0"]) for n in ("q", "k", "v"))
    heads, size = 3, 8

    def split(t):
        return t.reshape(B, T, heads, size).permute(0, 2, 1, 3)

    qh, kh, vh = split(q), split(kk), split(v)
    e = qh @ kh.transpose(-1, -2) / np.sqrt(size)
    e = torch.exp(e - e.max(dim=-1, keepdim=True).values)
    mask = (words_idx != 0).float()[:, None, None, :]
    e = e * mask
    a = e / (e.sum(dim=-1, keepdim=True) + 1e-7)
    y = (a @ vh).permute(0, 2, 1, 3).reshape(B, T, heads * size)
    y = relu(y @ W["MHSA/MHSA_Wo:0"])
    ctx = torch.cat([h, y], dim=-1)  # 536
    em = ctx @ W["DENSE/kernel:0"] + W["DENSE/bias:0"]
    U, bs, be = W["CRF/U:0"], W["CRF/b_start:0"], W["CRF/b_end:0"]
    return [viterbi(em[b, : int(lengths[b])], U, bs, be) for b in range(B)]


def strict_scores(test, preds):
    """Li et al.'s triplet P/R/F1 (evaluate.ipynb): exact cause & effect word match."""
    ap = sum(len(t["gold"]) for t in test)
    pp = tp = 0
    for t, p in zip(test, preds):
        if p == 0:
            continue
        pp += len(p)
        for gc, ge in t["gold"]:
            for pc, pe in p:
                if gc == pc and ge == pe:
                    tp += 1
    pre = tp / pp if pp else 0
    rec = tp / ap if ap else 0
    f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0
    return {"precision": pre, "recall": rec, "f1": f1, "tp": tp, "pp": pp, "ap": ap}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("ckpt_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--with-whitespace", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    w2i, c2i, test = D.build(args.corpus)
    assert len(w2i) + 1 == 15539 and len(c2i) + 1 == 69
    n = len(test)
    words_idx = torch.zeros(n, D.MAX_WLEN, dtype=torch.long)
    chars_idx = torch.zeros(n, D.MAX_WLEN, D.MAX_CLEN, dtype=torch.long)
    lengths = []
    for i, t in enumerate(test):
        ws = t["words"][: D.MAX_WLEN]
        lengths.append(len(ws))
        words_idx[i, : len(ws)] = torch.tensor([w2i[w] for w in ws])
        for j, w in enumerate(ws):
            cs = [c2i[c] for c in w][: D.MAX_CLEN]  # pad/truncate 'post'
            chars_idx[i, j, : len(cs)] = torch.tensor(cs)
    flair = flair_embeddings([t["words"] for t in test], bool(args.with_whitespace), out / f"flair_ws{args.with_whitespace}.npy")

    results = {}
    for ck in sorted(Path(args.ckpt_dir).glob("*.hdf5")):
        W = load_weights(ck)
        tags = []
        for s in range(0, n, 64):
            tags += predict(W, words_idx[s : s + 64], chars_idx[s : s + 64], flair[s : s + 64], lengths[s : s + 64])
        preds = []
        for t, tg in zip(test, tags):
            r = final_result(np.array(tg + [0] * (D.MAX_WLEN - len(tg))), t["words"])
            preds.append(0 if r == 0 else [([t["words"][i] for i in m[0]], [t["words"][i] for i in m[-1]]) for m in r])
        sc = strict_scores(test, preds)
        results[ck.name] = sc
        print(ck.name, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in sc.items()}), flush=True)
        with open(out / f"pred_{ck.stem}_ws{args.with_whitespace}.json", "w") as fp:
            json.dump([{"id": t["id"], "words": t["words"], "tags": tg, "pred": p, "gold": t["gold"]} for t, tg, p in zip(test, tags, preds)], fp)
    f1s = np.array([r["f1"] for r in results.values()])
    ps = np.array([r["precision"] for r in results.values()])
    rs = np.array([r["recall"] for r in results.values()])
    print(f"MEAN  P {ps.mean():.4f}±{ps.std():.4f}  R {rs.mean():.4f}±{rs.std():.4f}  F1 {f1s.mean():.4f}±{f1s.std():.4f}   (published: P 0.8333±0.0042 R 0.8581±0.0021 F1 0.8455±0.0028)")


if __name__ == "__main__":
    main()
