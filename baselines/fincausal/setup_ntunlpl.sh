#!/usr/bin/env bash
# Set up the NTUNLPL FinCausal 2020 Task 2 system (Kao et al. 2020) on CREATE.
# Their code: https://github.com/pxpxkao/FinCausal-2020 (no license file; the paper says
# it's released for academic use). It is fetched here at a pinned commit, not vendored.
#
# Environment: their requirements.txt, except
# - torch 1.6.0 -> 1.8.1+cu111: 1.6 has no CUDA 11 build, and A100s need CUDA >= 11;
# - stanza 1.1.1 -> 1.3.0: 1.1.x downloads its models from nlp.stanford.edu, which was
#   unreachable (2026-11-27) from both CREATE and a Mac; 1.3.0 is the oldest release
#   whose models are on Hugging Face. Used only for tokenisation (+ POS tags, unused by
#   their submitted BIO/Viterbi system).
# Python 3.8 (their tokenizers/numpy pins have no wheels for newer Pythons).
set -euo pipefail

ROOT=${NTUNLPL_ROOT:-/scratch/users/$USER/fleche/event_extraction-ch3/ntunlpl}
SHA=7b30a8abb660c3bd988c6e77ee2803e964afa426
mkdir -p "$ROOT"

if [ ! -d "$ROOT/src/.git" ]; then
    git clone https://github.com/pxpxkao/FinCausal-2020 "$ROOT/src"
fi
git -C "$ROOT/src" checkout --quiet "$SHA"
git -C "$ROOT/src" log -1 --format='NTUNLPL code at %H (%cd)'

uv venv --clear --python 3.8 "$ROOT/venv"
VIRTUAL_ENV="$ROOT/venv" uv pip install \
    "torch==1.8.1+cu111" -f https://download.pytorch.org/whl/torch_stable.html \
    numpy==1.19.2 pandas==1.1.2 scikit-learn==0.23.2 scipy==1.5.2 seqeval==0.0.12 \
    stanza==1.3.0 tokenizers==0.8.1 sentencepiece==0.1.91 sacremoses==0.0.43 \
    regex==2020.7.14 filelock==3.0.12 requests tqdm nltk==3.5 \
    "protobuf==3.13.0" huggingface_hub

# Stanza English models (tokenize + pos), used by their preprocess.py.
STANZA_RESOURCES_DIR="$ROOT/stanza" "$ROOT/venv/bin/python" -c \
    "import stanza; stanza.download('en', processors='tokenize,pos', verbose=False)"

# NLTK punkt, used by their copy of the official scorer (task2_evaluate.py).
"$ROOT/venv/bin/python" -c "import nltk; nltk.download('punkt', download_dir='$ROOT/nltk_data', quiet=True)"

# bert-base-cased as a local folder: transformers 2.9 resolves shortcut names to the
# retired S3 URLs, but accepts a directory with config.json, vocab.txt, pytorch_model.bin.
"$ROOT/venv/bin/python" - "$ROOT/bert-base-cased" <<'EOF'
import sys
from huggingface_hub import hf_hub_download
for f in ("config.json", "vocab.txt", "pytorch_model.bin"):
    hf_hub_download("bert-base-cased", f, local_dir=sys.argv[1])
print("bert-base-cased ->", sys.argv[1])
EOF

"$ROOT/venv/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
du -sh "$ROOT"
