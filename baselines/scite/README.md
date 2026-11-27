# SCITE baseline under our metric

Re-evaluates Li et al.'s SCITE model (BiLSTM-CRF with Flair embeddings, char-CNN and
multi-head self-attention; "Causality extraction based on self-attentive BiLSTM-CRF with
transferred embeddings", Neurocomputing 2021) on our 191 SCITE evaluation items, so the
SCITE-Baseline row uses the same token P/R/F1/EM as our models.

The authors' released checkpoints are Keras 2.2.4 models. `scite_infer.py` is a PyTorch
re-implementation of their forward pass. It reads the checkpoint weights as plain arrays
with h5py: no Keras code or serialised Python from the checkpoints is executed.

## Inputs (not in this repository)

- SCITE corpus: `train-corpus.xml` and `test-corpus.xml` from
  https://github.com/Das-Boot/scite (`corpus/`).
- Checkpoints: the authors' `logs` download linked from their README. Only the final
  model is used, `FLAIR-True_CHAR-cnn_LSTM_MHSA-True_CRF`, `test/*.hdf5` (5 seeds).
- Flair `news-forward` and `news-backward` embeddings (downloaded by flair).

## Files

- `scite_data.py`: their preprocessing (`data_prep.ipynb`) in plain Python, including
  Keras' `text_to_word_sequence`. Rebuilds their 15,539-word and 69-character indices
  exactly.
- `scite_infer.py`: forward pass (Keras LSTM with hard-sigmoid gates, masked char-CNN,
  3x8 self-attention, CRF Viterbi decoding) and their strict triplet metric.
- `tag2triplet.py`: their tag-to-triplet decoder, unmodified.
- `score_ours.py`: takes the first predicted triplet per sentence, converts it to our
  tagged format and scores it with `chatgpt/metrics.py`.

## Usage

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scite_infer.py CORPUS_DIR CKPT_DIR out/strict
.venv/bin/python score_ours.py out/strict ../../data/scite/dev.json ../.. out/ours
```

## Results

Strict triplet metric, all 786 test sentences (296 triplets), mean ± std over the 5
seeds: P 0.8333 ± 0.0042, R 0.8581 ± 0.0021, F1 0.8455 ± 0.0028. This matches the
paper's reported numbers exactly, which checks the re-implementation.

Our metric, 191 causal sentences (first triplet only): P 93.67 ± 1.27, R 87.78 ± 0.71,
F1 90.63 ± 0.86, EM 89.79 ± 0.44.

Caveats:

- Our 191 items are their test corpus restricted to causal sentences. 65 have several
  gold triplets and 70 get several predicted triplets; only the first is scored, as in
  our data conversion.
- Their per-seed checkpoints appear to be selected by epoch on the test set.
