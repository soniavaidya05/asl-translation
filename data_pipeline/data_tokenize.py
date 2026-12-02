import json
import re
from collections import Counter
from pathlib import Path

PAD, BOS, EOS, UNK = 0, 1, 2, 3

def get_vocab(path, sentences=None, min_freq=2, rebuild=False):
    vocab_path = Path(path)
    if rebuild or not vocab_path.exists():
        if sentences is None:
            raise FileNotFoundError(f"{vocab_path} does not exist; run prepare_data.py first")
        vocab = build_vocab(sentences, min_freq)
        vocab_path.parent.mkdir(parents=True, exist_ok=True)
        vocab_path.write_text(json.dumps(vocab))
    else:
        vocab = json.loads(vocab_path.read_text())
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    return vocab, word_to_idx

def split_words(sentence):
    return re.findall(r"[a-z0-9']+|[.,!?]+", sentence.lower())

def build_vocab(sentences, min_freq=2):
    counts = Counter(w for s in sentences for w in split_words(s))
    words = sorted(w for w, count in counts.items() if count >= min_freq)
    return ["<pad>", "<bos>", "<eos>", "<unk>"] + words

def encode(sentence, word_to_idx):
    return [BOS] + [word_to_idx.get(w, UNK) for w in split_words(sentence)] + [EOS]

def decode(ids, vocab):
    words = []
    for i in ids:
        if i == EOS:
            break
        if i not in (PAD, BOS):
            words.append(vocab[i])
    return " ".join(words)
