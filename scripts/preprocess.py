import sys
from pathlib import Path

import pandas as pd
import yaml
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.matching import load_translations, sentence_lookup, matching
from src.data.load_dataset import load_clip, split_channels
from src.data.cleaning import clean_channels
from src.data.normalize import normalize_body, normalize_hands, normalize_face, zero_fill

def process_clip(clip_dir):
    raw = load_clip(clip_dir)
    channels = split_channels(raw)

    cleaned, report = clean_channels(channels)

    normed = {
        "body": normalize_body(cleaned["body"]),
        "hands": normalize_hands(cleaned["hands"]),
        "face": normalize_face(cleaned["face"]),
    }
    normed = zero_fill(normed)
    return normed, report

def preprocess_data(split):
    cfg = yaml.safe_load(open(ROOT / "configs" / "preprocess.yaml"))
    keypoints_dir = ROOT / cfg["data_src"][split]["keypoints_dir"]
    csv_path = ROOT / cfg["data_src"][split]["translations_csv"]
    fps = cfg["fps"]
    output_dir = ROOT / cfg["processed_dir"] / split
    rows = []
    short = 0

    df = load_translations(csv_path)
    lookup = sentence_lookup(df)
    found, folder_only, csv_only = matching(keypoints_dir, lookup)

    for id, clip in found.items():
        num_frames = len(list(Path(clip["clip_dir"]).iterdir()))
        if num_frames / fps < 0.5:
            short += 1
            continue
        normed, report = process_clip(clip["clip_dir"])
        np.savez_compressed(output_dir / "saved_arrays" / f"{id}.npz", **normed)
        rows.append({"clipp_id": id, "sentence": clip["sentence"], "num_frames": num_frames})
    pd.DataFrame(rows).to_csv(output_dir / "index.csv", index=False)