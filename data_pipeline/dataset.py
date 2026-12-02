import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from data_pipeline.data_tokenize import encode

PAD = 0

class How2SignDataset:
    def __init__(self, processed_dir, split, word_to_id):
        self.dir = processed_dir / split
        self.rows = pd.read_csv(self.dir / "index.csv").to_dict("records")
        self.word_to_id = word_to_id

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        clip_id = row["clip_id"]
        data = np.load(self.dir / "saved_arrays" / f"{clip_id}.npz")

        item = {}
        for channel in ("hands", "face", "body"):
            val = data[channel]
            item[channel] = torch.from_numpy(val).float().reshape(val.shape[0], -1)
        item["tokens"] = torch.tensor(encode(row["sentence"], self.word_to_id))
        item["clip_id"] = clip_id
        return item

def add_padding(batch):
    lengths = torch.tensor([b["hands"].shape[0] for b in batch])
    out = {k: pad_sequence([b[k] for b in batch], batch_first=True) for k in ("hands", "face", "body")}

    # Keep track of which frames are padded (with the key src_pad_mask)
    max_frames = out["hands"].shape[1]
    out["frame_pad_mask"] = torch.arange(max_frames)[None, :] >= lengths[:, None]
    out["tokens"] = pad_sequence([b["tokens"] for b in batch], batch_first=True, padding_value=PAD)

    # Keep track of tokens that were padded
    out["target_pad_mask"] = out["tokens"] == PAD
    out["clip_ids"] = [b["clip_id"] for b in batch]
    return out

def get_dataloader(processed_dir, split, word_to_id, batch_size=16, shuffle=False):
    dataset = How2SignDataset(processed_dir, split, word_to_id)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=add_padding)