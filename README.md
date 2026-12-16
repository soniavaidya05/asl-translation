# ASL-Translation

## Introduction
American Sign Language (ASL) is a natural language expressed through movements of the hands, face, and body. ASL users frequently encounter communication barriers, motivating the development of models that translate ASL into English. We built a transformer encoder-decoder that takes sequences of hand, face, and body keypoints and generates English sentences, with three interchangeable fusion strategies. The first is early fusion, which concatenates channel features before encoding. Next is cross-channel attention, which encodes each channel separately and allows it to attend to the others. Finally, we implemented bottleneck fusion, which restricts information exchange between channels to four shared tokens.

## Model

### Model architecture
We train one Transformer encoder-decoder per strategy (early fusion, cross-channel attention, bottleneck fusion). The encoder builds context-aware representations of the sign video using self-attention and the decoder generates an English sentence one word at a time using cross attention to look at any point in the video. This is important since translation is non-monotonic. All three fusion strategies share the same pipeline: embedding, positional encoding, encoder and decoder. They differ only in how they fuse the three channels within the encoder, this architecture is shown in the figure below:

![Model arch](figures/architecture_fig.png)

Forward pass:

1. **Input sample**: keypoints from one sign video, split into 3 channels : hands, face and body. Stored as a tensor of size $[B, T, N_c]$: batch size $B$, $T$ frames, $N_c$ total keypoint numbers per frame. A padding mask of size $[B,T]$. Target sentences are a tensor of size $[B,L]$, $L$ is the number of tokens stored as IDs.

2. **Embedding and Positional Encoding**:Neural network with one layer: linear map projecting keypoints to $d$-dimensional vector, BatchNorm, Softsign activation function producing a tensor of size $[B, T, d]$ per channel. A fixed sinusoidal positional encoding is added to each frame
- Cross-channel and bottleneck strategies embed each channel separately and feed embedding to channel-specific encoder
- Early fusion strategy concatenates raw keypoints from all channels, embeds this and feeds it to encoder

3. **Encoder**: 
- Channel-specific encoder: single-layer with multi-head self-attention (four heads) and feed forward network ($d \to d_{ffn}\to d$ ). Both blocks use dropout, residual connection and a post LayerNorm. The output $h_c \in \mathbb{R}^{[B, T, d]}$ now has context from other frames in its own channel.
- Early fusion uses encoder above but with three layers on concatenated embedding.

- Cross-channel and bottleneck fusion use channel-specific encoder with one of the two encoders below
    - Cross-channel encoders: Two layers, channel $c$ creates query vectors using LayerNorm($h_c$) and creates key, value vectors using LayerNorm($h_j$, $j \neq c$) concatenated along the time axis. Attention block followed byfeedforward network with a residual connection. Pre-LayerNorm, one attention head, and no dropout. Output from all three channels are concatenated along time axis to produce a tensor of size ${[B, 3T, d]}$.
    - Channels exchange information through $M$ shared bottleneck tokens, $Z \in \mathbb{R}^{[B, M, d]}$. Two layers, $Z$ is learned in the first layer, the second layer gets the averaged tokens from the first. Every layer appends $Z$ to $h_c$ producing $[B, T+M, d]$. This is fed to a Transformer encoder (same as channel specific encoder, except feed forward uses GELU). Result is split to give $h_c' \in \mathbb{R}^{[B, T, d]}$ and a channel specific update for bottleneck tokens $Z_c \in \mathbb{R}^{[B, M, d]}$. $Z_c$ are averaged to give a tensor of size $[B, M,d]$ as input for next layer. The final output from each channel and the updated tokens are concatenated along the time axis to give a $[B, 3T+M,d]$ tensor.

4. **Decoder**: all three strategies use standard Transformer decoder with one layer. Target sentence is converted to a $d$-dimensional embedding with the same positional encoder as before. Each decoder layer uses masked self-attention block followed by cross-attention. The next block is a feedforward network with the same structure as channel-specific encoder. A final linear layer with softmax, maps the output to a score over the vocabulary. 

### Parameter count

Embedding size: $d=128$ \
Feed forward network hidden units: $d_{ffn}=512$ \
Vocabulary size: $V=9939$ 

1. *Embedding*: Linear map $\rightarrow$ BatchNorm $\rightarrow$ SoftSign
    - Hands: $(84(128) + 128) + 2(128) = 11136$
    - Face: $(140(128) + 128) + 2(128) = 18304$
    - Body: $(26(128) + 128) + 2(128) = 3712$
    - Early fusion will concatenate raw keypoints: $(250(128) + 128) + 2(128) = 32384$

2. *Encoder Layer:* 
    - Self attention: $Q+K+V$ +(Layer that combines four head output) = $4(d^2+d) = 66048$
    - Feed forward: $d \rightarrow d_{ffn} \rightarrow d \quad (d\times d_{ffn} + d_{ffn}) + (d\times d_{ffn}+d)= 131712$
    - LayerNorm(2): $4d = 512$
    - All fusion strategies have three encoder layers: $3(512+66048+131712) = 3(198272)=594816$

3. *Fusion encoders*: only for bottleneck and cross-channel
    - Cross channel : $Q +K +V$ $\rightarrow$ feedforward $\rightarrow$ 2 LayerNorm (for 3 channels and two layers)
        - $3 \times 2 \times(3(d^2+d) + 131712 + 2(128)) = 1090560$
    - Bottleneck: two full encoder layers for each channel, 4 learned tokens
        - $(3 \times 2 \times(198272)) + (4 \times 128)= 1190144$

4. *Decoder*: 
    - Token embedding = $V \times d = 1272192$
    - One decoder layer (self-attention  $\rightarrow$ cross-attention  $\rightarrow$ feed forward  $\rightarrow$ 3 LayerNorm)= $66048 + 66048+131712 + (768) = 264576$
    - Output layer = $(d \times V) + V = 1282131$

**Total**:
- Early fusion: $32382 + 594816 + 2818899 = 3446099$
- Cross channel: $33152 + 594816 + 1090560 + 2818899 = 4537427$
- Bottleneck: $33152 + 594816 + 1190144 + 2818899 = 4637011$

### Example of successful and unsuccessful translation 

<!-- ![Examples](figures/Good&Bad_example.png) -->

|  *Exact short match* | |                          
|----------------------|---------------------------|
|  Reference| hi!|
|  Prediction| hi!|



|  *Greeting matched, rest wrong*   | |                          
|----------------------|---------------------------|
|  Reference| hi, i’m [name] with [website] and i’m going to talk to you about how to become a portrait photographer.|
|  Prediction| hi, i’m <unk\> <unk\> <unk\> <unk\>, i’m going to talk about how to do a <unk\> <unk\>|

|  *Failure* | |                          
|----------------------|---------------------------|
|  Reference| it’s extremely painful.|
|  Prediction| you can see that there.|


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
<table>
  <tr>
    <td align="center" width="33%">
      <img src="images/early.png" alt="Early fusion" width="100%">
      <br>
      <strong>Early fusion</strong>
    </td>
    <td align="center" width="33%">
      <img src="images/cross_channel.png" alt="Cross-channel attention" width="100%">
      <br>
      <strong>Cross-channel attention</strong>
    </td>
    <td align="center" width="33%">
      <img src="images/bottleneck.png" alt="Bottleneck fusion" width="100%">
      <br>
      <strong>Bottleneck fusion</strong>
    </td>
  </tr>
  <tr>
    <td colspan="3" align="center">
      <em>Training and validation loss over 20 epochs using the final hyperparameters (seed 42).</em>
    </td>
  </tr>
</table>

All models use $d=128$, feed-forward size 512, four bottleneck tokens and a vocabulary of 9,939 tokens, all attention layers have four heads and dropout of 0.1, except the cross-channel fusion layers, which have one head and no dropout.
All models use $d=128$, feed-forward size 512, four bottleneck tokens and a vocabulary of 9,939 tokens; all attention layers have four heads and dropout of 0.1, except the cross-channel fusion layers, which have one head and no dropout.
We chose the training settings by tuning early fusion on validation loss, keeping the checkpoint with the lowest validation loss.
With batch size 4 and no weight decay, validation loss started rising after 3 to 7 epochs depending on the learning rate (overfitting), and more dropout (0.2) or a narrower model did not help.
Adding weight decay ($10^{-4}$) stopped this: at batch size 4 it gave the lowest validation loss of any run (4.19, still falling at epoch 10), but at 265 s per epoch.
Batch size 16 with the same weight decay reached 4.24 at 120 s per epoch, and batch size 32 was worse (4.28), so we used batch size 16 for all three models to fit them within our Colab compute.
We also scored one batch size 4 run without weight decay (learning rate $10^{-4}$, best validation loss 4.21 at epoch 7) on the test set, and it reached 1.43 BLEU-4, so a slower setting would likely raise every model's score.
With 10 epochs, every model still had its lowest validation loss at the last epoch, so for the final comparison each model was trained for 20 epochs with three seeds; the best epoch was then 15 to 20, and the best validation loss improved by 0.02 to 0.04 over the 10-epoch runs.
Models were trained on Colab GPUs in separate sessions, and the same configuration varied by up to about 30\% in time per epoch between sessions, so training times are approximate, evaluation runs on one GPU.

## Results

### Quantitative measure to evaluate results
e measure translation quality with BLEU, computed over the whole test set with SacreBLEU on lowercased text with its default settings.
BLEU counts the $n$-grams (runs of $n$ consecutive words) that a prediction shares with the reference, on a scale of 0 to 100, with a penalty for predictions shorter than the references; BLEU-4, our main metric, combines matches of one to four words, and is the standard metric in prior How2Sign work.
We do not report accuracy, because a sentence can be translated correctly in many wordings; only one of the 20,592 predictions from all runs matches its reference exactly.

### Quantitative and qualitative results
All models are trained three times with different random seeds (42, 52, and 62) for 20 epochs with Adam (learning rate $10^{-4}$, weight decay $10^{-4}$, batch size 16); we keep the checkpoint with the lowest validation loss, reached at epoch 15 to 20, choose the most likely word at each step, and report the mean and standard deviation over the three seeds (details in Appendix~\ref{app:training}).

Early fusion is our baseline: it has the same depth and decoder as the other models but no separately encoded channels to fuse. Two further baselines ignore the video: one outputs the most common training sentence, and the other outputs the 20 most frequent training words, 20 being the average training sentence length.

All three models beat both baselines on BLEU-2 to BLEU-4
The most-frequent-words baseline has the highest BLEU-1 but almost no longer matches, since common words such as ``the'' appear in almost every reference, which is why we rank models by BLEU-4.

Bottleneck fusion beats both early fusion and cross-channel attention on 1,999 of the 2,000 bootstrap test sets ($p<0.001$), while the gap between cross-channel attention and early fusion is not significant (it wins on 85\% of them, $p=0.15$).
The bootstrap holds the trained checkpoints fixed, and the seeds differ about as much as the models where BLEU-4 ranges from 0.85 to 1.28 for early fusion, 0.72 to 1.28 for cross-channel attention and 1.12 to 1.30 for bottleneck fusion, whose worst seed is below the best seed of each other model, so three seeds are too few to call the ranking conclusive.
Early fusion has the highest BLEU-1 to BLEU-3, so it matches more single words and short phrases, but fewer four-word runs.

### Justification of results

Beating fixed-output baselines does not prove that a model uses the video, so we score each model's predictions against random permutations of the references.

For bottleneck fusion the real BLEU-4 is higher than all 600 shuffled scores, and every cross-channel seed beats at least 97\% of its shuffles, but for one early fusion seed the real score (0.85) is no higher than its shuffled score, so that run's predictions are not measurably related to their clips.
Shuffled references still give 0.87, 0.85 and 0.91 BLEU-4 (early fusion, cross-channel attention, bottleneck fusion), so general sentences that partly match any reference account for most of each score; the part lost by shuffling is largest for bottleneck fusion (0.33 BLEU-4, against 0.15 for early fusion and 0.23 for cross-channel attention), so part of its gain is specific to the clips.

For context on the difficult of this problem, a pose-only T5 model trained from scratch on How2Sign reaches 0.86 BLEU, which close to our scores, and pretrained video (I3D) features reach 8.03~\citep{tarres2023sign}. Note however, that the setups for these experiments are differ, so it is context only.

## Ethical Considerations
Incorrect translations could change a signer's meaning while still producing fluent English. This risk was evident in the models' predicted translations, which sometimes matched a greeting or introductory phrase while missing important sentence-specific context. These partial matches could give a misleading impression of understanding while missing the core information that the signer intended to communicate. 

In addition, How2Sign has limited signer diversity and controlled recording conditions, with signers shared across the training, validation and test splits (duarte2021how2sign). Our results therefore cannot establish reliability for unfamiliar signers or everyday settings. 

Keypoint filtering may also remove meaningful hand or facial information. We document our preprocessing decisions in the Data section of our final report, and low detection confidence should be read as uncertainty rather than linguistic irrelevance. 

We follow the dataset's research-use and noncommercial conditions and do not assume that keypoints guarantee anonymity. A system like ours should also not be used in place of qualified interpreters, since its errors are fluent and hard to notice. Any future deployment would require evaluation with Deaf users and people with ASL expertise, while preserving users' choice of communication support and access to qualified interpreters.

## Authors
Fall 2026 CSC413 final project by Sonia Vaidya, Izabelle Marianne, Bowale Adetunji, and Takatoshi Lee. 

### Work Division
All authors contributed to report writing. 
- Bowale: Developed and worked on the data pipeline, including the config scripts which are required to properly download and prepare the data locally.
- Izabelle: Implemented cross-channel encoder and decoder and early fusion strategy 
- Sonia: Implemented transformer encoder-decoder, training scripts, trained and validated all models across three seeds.
- Takatoshi: Implemented bottleneck fusion and BLEU evaluation, and tested the 3 models across three seeds.
