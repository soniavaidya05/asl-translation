# ASL-Translation

## Introduction

## Model

## Data

### Source
The data used in our project to train our model was obtained from [How2Sign](https://how2sign.github.io/) (Duarte et al., *How2Sign: A Large-scale Multimodal Dataset for Continuous American Sign Language*, Conference on Computer Vision and Pattern Recognition (CVPR), 2021). In our project we used the B-F-H 2D Keypoints clips (frontal view) in particular for the training, validation and 
test datasets. The keypoints are OpenPose 2D points with 25 points for the body, 70 points for the face and 21 points for the hands per frame, each point has a confidence value ([OpenPose Docs](https://cmu-perceptual-computing-lab.github.io/openpose/web/html/doc/md_doc_02_output.html)). 
For the translated sentence we used the English Translation (manually re-aligned). 

### Summary 
In the dataset there are a total of 35,263 sentences which all vary in topic and length. The minimum sentence length in the dataset is 1 word and the maximum sentence length is 
195 words. Furthermore, within the dataset there is a total of 2,456 videos. The sentences and videos are split across the data splits (train, validation and test). After data preprocessing 
clips with duration less than 0.5 seconds are removed and the statistics in the data is as follows:

|                               | Training | Validation | Test |
|-------------------------------|--------|---|---|
| Sentences (before preprocess) | 31,165 | 1,741 | 2,357 |
| Videos   (before preprocess)  | 2,192  | 115 | 149 |
| Clips used                    | 30,426 | 1,703 | 2,288 |
| Longest clip                  | 86.0 s | 58.7 s  | 44.0 s |
| Longest sentence              | 198 words | 106 words | 118 words |

### Transformation
Each clip in the dataset runs through our data pipline and undergoes the following transformations:
1. **Matching** each clip iis matched to it's associated english sentence and clips with no matching clip are removed.
2. **Filtering** clips shorter than 0.5 seconds are removed.
3. **Channel split** each frame in the clip is split into three channels: body, hands and face. 
4. **Cleaning** keypoints with confidence less than 0.1 are marked as missing and the value is filled by linear interpolation. 
5. **Normalization** each channel is centered on a reference point and divided by a reference length, such that the position of each channel does not have an impact on the translation. 
6. **Filling and clipping** keypoints still missing after the interpolation are set to 0. Furthermore, all values are checked and clipped to the range [-10,10]. 
7. **Tokenization** sentences in the dataset are converted to lowercase, split into words and punctation and then are wrapped by `<bos>` and `<eos>`.

Download instructions for the data and summary of each file in the data_pipeline are found in [`data_pipeline/README.md`](data_pipeline/README.md).

### Train / Validation / Test Split
The dataset from [How2Sign](https://how2sign.github.io/) already splits the datasets into train / validation / test datasets. Within our project we used the predefined splits 
to train and test our model. 

## Training

## Results

## Ethical Considerations

## Authors
Fall 2026 CSC413 final project by Sonia Vaidya, Izabelle Marianne, Bowale Adetunji, and Takatoshi Lee. 

### Work Division
All authors contributed to report writing. 
- Bowale: Developed and worked on the data pipeline, including the config scripts which are required to properly download and prepare the data locally. 
