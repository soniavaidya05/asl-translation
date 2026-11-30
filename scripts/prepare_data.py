import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

from scripts.preprocess import preprocess_data
from src.data.dataset import get_dataloader
from src.data.tokenize import get_vocab

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    cfg = yaml.safe_load(open(ROOT / "configs" / "preprocess.yaml"))
    processed_dir = ROOT / cfg["processed_dir"]

    # Assume that all three datasets have been downloaded in the
    # directory data/raw/* (where * is the dataset partition (train, validation, test)
    for split in ["train", "val", "test"]:
        preprocess_data(split)

    # Use the train set to build the vocabulary used for tokenization.
    # Must have the training data downloaded
    sentences = pd.read_csv(processed_dir / "train" / "index.csv")["sentence"]
    vocab, word_to_id  = get_vocab(ROOT / cfg["vocab_path"],sentences)

    print(f"vocab built from train: {len(vocab)} words")

    # Verify that the batches have the right shapes and come out as expected
    loader = get_dataloader(processed_dir / "train", "train", word_to_id, batch_size=4)
    batch = next(iter(loader))
    for k, v in batch.items():
        if torch.is_tensor(v):
            print(k, tuple(v.shape))

if __name__ == "__main__":
    main()