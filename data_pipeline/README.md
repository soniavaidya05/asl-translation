# Data pipeline

This module handles the data required for the model. It includes steps on how to download the data into the right directories and how to process and clean the 
data. 

## Installation
To install the data first create the following directories in the repo's root: `data/raw/training`, `data/raw/training/translations`,  `data/raw/validation`, `data/raw/validation/translations`, `data/raw/test`, `data/raw/test/translations`. Then run the 
following commands to download the dataset:

For the reference the right directories for the dataset can be found in this file: [Config file](configs/preprocess.yaml)

```bash
# from the repo root
for s in training validation test; do mkdir -p data/raw/$s/translations; done
  
# Training dataset
cd data/raw/training
wget --load-cookies /tmp/cookies.txt "https://docs.google.com/uc?export=download&confirm=$(wget --quiet --save-cookies /tmp/cookies.txt --keep-session-cookies --no-check-certificate 'https://docs.google.com/uc?export=download&id=1TBX7hLraMiiLucknM1mhblNVomO9-Y0r' -O- | sed -rn 's/.*confirm=([0-9A-Za-z_]+).*/\1\n/p')&id=1TBX7hLraMiiLucknM1mhblNVomO9-Y0r" -O train_2D_keypoints.tar.gz && rm -rf /tmp/cookies.txt
tar -xf train_2D_keypoints.tar.gz && rm -rf train_2D_keypoints.tar.gz
wget --load-cookies /tmp/cookies.txt "https://docs.google.com/uc?export=download&confirm=$(wget --quiet --save-cookies /tmp/cookies.txt --keep-session-cookies --no-check-certificate 'https://docs.google.com/uc?export=download&id=1dUHSoefk9OxKJnHrHPX--I4tpm9QD0ok' -O- | sed -rn 's/.*confirm=([0-9A-Za-z_]+).*/\1\n/p')&id=1dUHSoefk9OxKJnHrHPX--I4tpm9QD0ok" -O translations/how2sign_realigned_train.csv && rm -rf /tmp/cookies.txt
cd -

# Validation dataset
cd data/raw/validation
wget --load-cookies /tmp/cookies.txt "https://docs.google.com/uc?export=download&confirm=$(wget --quiet --save-cookies /tmp/cookies.txt --keep-session-cookies --no-check-certificate 'https://docs.google.com/uc?export=download&id=1JmEsU0GYUD5iVdefMOZpeWa_iYnmK_7w' -O- | sed -rn 's/.*confirm=([0-9A-Za-z_]+).*/\1\n/p')&id=1JmEsU0GYUD5iVdefMOZpeWa_iYnmK_7w" -O val_2D_keypoints.tar.gz && rm -rf /tmp/cookies.txt
tar -xf val_2D_keypoints.tar.gz && rm -rf val_2D_keypoints.tar.gz
wget --load-cookies /tmp/cookies.txt "https://docs.google.com/uc?export=download&confirm=$(wget --quiet --save-cookies /tmp/cookies.txt --keep-session-cookies --no-check-certificate 'https://docs.google.com/uc?export=download&id=1Vpag7VPfdTCCJSao8Pz14rlPfekRMggI' -O- | sed -rn 's/.*confirm=([0-9A-Za-z_]+).*/\1\n/p')&id=1Vpag7VPfdTCCJSao8Pz14rlPfekRMggI" -O  translations/how2sign_realigned_val.csv && rm -rf /tmp/cookies.txt
cd -

# Test dataset
cd data/raw/test
wget --load-cookies /tmp/cookies.txt "https://docs.google.com/uc?export=download&confirm=$(wget --quiet --save-cookies /tmp/cookies.txt --keep-session-cookies --no-check-certificate 'https://docs.google.com/uc?export=download&id=1g8tzzW5BNPzHXlamuMQOvdwlHRa-29Vp' -O- | sed -rn 's/.*confirm=([0-9A-Za-z_]+).*/\1\n/p')&id=1g8tzzW5BNPzHXlamuMQOvdwlHRa-29Vp" -O test_2D_keypoints.tar.gz && rm -rf /tmp/cookies.txt
tar -xf test_2D_keypoints.tar.gz && rm -rf test_2D_keypoints.tar.gz
wget --load-cookies /tmp/cookies.txt "https://docs.google.com/uc?export=download&confirm=$(wget --quiet --save-cookies /tmp/cookies.txt --keep-session-cookies --no-check-certificate 'https://docs.google.com/uc?export=download&id=1AgwBZW26kFHS4CWNMQTCMPGkBPkH3qCu' -O- | sed -rn 's/.*confirm=([0-9A-Za-z_]+).*/\1\n/p')&id=1AgwBZW26kFHS4CWNMQTCMPGkBPkH3qCu" -O  translations/how2sign_realigned_test.csv && rm -rf /tmp/cookies.txt
cd -
```
**Must have wget installed for the commands to work**: The commands used to download the dataset were gotten from the dataset's original repo: https://github.com/how2sign/how2sign.github.io/blob/main/download_how2sign.sh

**If the commands do not work, download the data directly from the website into the right directories and unzip them: https://how2sign.github.io/**

If the datatset takes up too much space, feel free to delete the `openpose_output/video`, as the videos are not used directly to train the model.

## Processing and Preparing the dataset
To process and prepare the data after the files have been downloaded, run the following from the repo's root

```bash
python3 -m data_pipeline.prepare_data
```

## What each file does
| File               | Purpose                                                                                                                                                                                   |
|--------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `cleaning.py`      | Masks keypoints with confidence < 0.1 and fills the gaps by interpolating across frames                                                                                                   |
| `dataset.py`       | Creates a class for the dataset which keeps track of the clips and encoded translated sentence, pads each batch to its longest clip length and returns masks for padded frames and tokens |
| `model/embed.py`   | Projects body, hands and face keypoints into 128-dim embeddings                                                                                                                           |
| `load_dataset.py`  | Loads a clip from the dataset and splits it into body, hands and face                                                                                                                     |
| `matching.py`      | Matches each clip with a translated English sentence                                                                                                                                      |
| `normalize.py`     | Normalizes the body, hands and face features in each clip                                                                                                                                 |
| `data_tokenize.py` | Gets and saves a vocabulary from sentences in the training dataset. Encodes each sentence using the vocabulary and decodes each encoded sentence                                          |
| `prepare_data.py`  | The main function that puts everything together in the data pipeline                                                                                                                      |
| `preprocess.py`    | Runs the data pipeline: load -> clean -> normalize and saves data for each clip                                                                                                           | 