import sys
from pathlib import Path

import pandas as pd
import yaml
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.matching import load_translations, sentence_lookup, matching
from data_pipeline.load_dataset import load_clip, split_channels
from data_pipeline.cleaning import clean_channels
from data_pipeline.normalize import normalize_body, normalize_hands, normalize_face, zero_fill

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
    (output_dir / "saved_arrays").mkdir(parents=True, exist_ok=True)
    rows = []
    short_clips = 0

    df = load_translations(csv_path)
    lookup = sentence_lookup(df)
    found, folder_only, csv_only = matching(keypoints_dir, lookup)

    if not found:
        raise RuntimeError(f"[{split}] No clips were matched to a translated sentence.\n"
                           f"  keypoints_dir: {keypoints_dir}\n"
                           f"  translations_csv: {csv_path}\n"
                           f"  clip folders without a sentence: {len(folder_only)}\n"
                           f"  sentences without a clip folder: {len(csv_only)}")

    for clip_id, clip in found.items():
        num_frames = len(list(Path(clip["clip_dir"]).glob("*.json")))
        # Minimum seconds per clip chosen to filter out is less than 0.5 seconds
        if num_frames / fps < 0.5:
            short_clips += 1
            continue
        normed, report = process_clip(clip["clip_dir"])
        np.savez_compressed(output_dir / "saved_arrays" / f"{clip_id}.npz", **normed)
        rows.append({"clip_id": clip_id, "sentence": clip["sentence"], "num_frames": num_frames})

    if not rows:
        raise RuntimeError(f"[{split}] All matched clips were shorter than 0.5 seconds")

    pd.DataFrame(rows).to_csv(output_dir / "index.csv", index=False)

    print(f"[{split}] saved {len(rows)} clips, skipped {short_clips} short clips, "
          f"{len(folder_only)} clips without a translated sentence, {len(csv_only)} sentences without an associated clip")