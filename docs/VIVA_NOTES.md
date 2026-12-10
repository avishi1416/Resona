# Viva notes: Resona in plain English

## 1. What the project does, in one breath

I train small neural networks to recognise six emotions from 3 seconds of speech. Then I check
whether fake training examples made by a GAN help, especially when real data is scarce. Before
using the fake examples, I throw away the ones a classifier does not clearly recognise as their
intended emotion ("confidence filtering"). Every test uses speakers the models never heard, plus
a second dataset recorded in a different studio.

## 2. Data

**CREMA-D**: 91 actors and about 7,400 clips. Each actor reads 12 sentences in 6 emotions.
The file name `1001_DFA_ANG_XX.wav` holds the actor (1001) and the emotion (ANG).

**RAVDESS**: 24 actors. I keep only audio-only speech files (modality 03, vocal channel 01), and
the 6 emotions that CREMA-D also has. "Calm" and "surprised" are dropped because CREMA-D has no
match for them. RAVDESS is used **only for testing** (cross-corpus).

The code finds the datasets by scanning `/kaggle/input` for `.wav` files and recognising the name
patterns, so the dataset folder names do not matter. Duplicate files (the RAVDESS upload has two
copies) are counted once.

**Labels everywhere:** 0 anger, 1 disgust, 2 fear, 3 happy, 4 neutral, 5 sad.

### Speaker-independent split

The CREMA-D actors are shuffled with a fixed seed (42) and split into 64 train, 13 validation and
14 test actors. No actor appears in two splits, and the code asserts this.

*Why:* if the same person is in train and test, the model can learn their voice instead of the
emotion, and the score looks better than it really is. A speaker-independent split measures
what we care about: emotion recognition for a new person.

## 3. Features: log-mel spectrograms

1. Resample every clip to 16 kHz mono. Fix it to exactly 3.0 s: shorter clips are zero-padded
   evenly on both sides, longer clips are cut from the middle.
2. Short-time Fourier transform: 1024-sample frames (64 ms), a step of 375 samples. That step
   gives 128 frames for 3 s.
3. Power spectrum → 64 **mel** bands. The mel scale spaces frequencies the way human hearing
   does: fine at low pitches, coarse at high pitches.
4. Convert to decibels (log). Loudness perception is roughly logarithmic, and the log also
   compresses the huge range of values. Everything more than 80 dB below the loudest point is
   clipped (`top_db=80`).
5. Result: a 64 × 128 image per clip.
6. **Normalisation:** for each mel band, subtract the mean and divide by the standard deviation.
   Both are computed on the **training** actors only. Using validation or test statistics would
   leak information about them.

The demo recomputes the same features with numpy only, using the saved mel filter matrix
(`mel_fb.npy`). A test checks that they match librosa (the difference is about 0.000004 dB).

## 4. Training set-up (the same for every model)

- AdamW optimiser, learning rate 0.001, weight decay 0.0001, cosine learning-rate decay, batch 32.
- Up to 40 epochs. **Early stopping**: after each epoch I measure UAR on the validation actors and
  keep the best epoch. I stop if it has not improved for 8 epochs.
- **Class-weighted cross-entropy:** rarer emotions get a larger weight in the loss, so the model
  cannot just favour the most common class.
- **Augmentation** (training only, can be switched off):
  - **SpecAugment**: blank out 2 random bands of up to 8 mel bands, and 2 random stretches of up
    to 16 time frames. This forces the model not to rely on one narrow region.
  - Gaussian noise (standard deviation 0.05).
  - Random time shift of up to 10 frames.
- **Data fractions:** 25%, 50% or 100% of the real training clips. The subset is stratified (the
  same share of each emotion) and fixed by a seed, so a given fraction is the same subset for
  every model, GAN and filter.
- Fixed seeds (Python, numpy, torch) and deterministic GPU settings where possible.

## 5. The models (all under 2 million parameters)

| Model | Parameters | Idea |
|---|---|---|
| MLP | 67k | Ignores time completely: only the mean and std of each mel band (128 numbers). A "how far does a simple summary get you" baseline. |
| CNN | 242k | 4 blocks of 3×3 convolution → batch norm → ReLU → 2×2 max-pool (32, 64, 128, 128 channels), then global average pooling and one linear layer. Treats the spectrogram like an image and learns local time-frequency patterns. |
| CRNN-LSTM | 748k | A small CNN pools only along frequency, so all 128 time steps remain. Then a bidirectional LSTM reads the sequence forwards and backwards. Attention pooling makes the summary. |
| CRNN-GRU | 584k | The same, with a GRU instead of an LSTM. |
| Transformer | 423k | Each of the 128 time frames is a token (64 mels → 128-dimensional vector), plus learned position embeddings. 3 encoder layers, 4 heads, mean pooling. |

**LSTM vs GRU.** Both are recurrent networks with gates that decide what to remember and what to
forget, which avoids vanishing gradients on long sequences. An LSTM has 3 gates and a separate
memory cell. A GRU has 2 gates and no separate cell. So a GRU is smaller and faster and often
works as well on short sequences like ours (128 steps). Testing both shows whether the extra
LSTM capacity matters here.

**Attention pooling.** Instead of averaging all time steps, the model gives each step a score
(`v · tanh(W h_t)`), turns the scores into weights with softmax, and takes the weighted sum.
Emotion often shows in a few moments, such as a stressed word or a laugh. Attention lets the
model focus on those moments, and the weights can be plotted to show where it focused.

**Transformers are data-hungry.** Self-attention has almost no built-in assumptions (no
"neighbouring pixels are related" like a CNN, no "time flows in order" like an RNN). It must
learn these patterns from data. With about 5,000 training clips, and only about 1,300 at 25%,
it usually does worse than a CNN or CRNN. The baseline table checks this.

**Model selection:** all models are trained once at 100% data. The **top 2 by validation UAR** go
into the main experiment. The test set is never used to choose.

## 6. Conditional DCGAN

A GAN has two networks that compete. The **generator** turns random noise into a fake
spectrogram. The **discriminator** tries to tell real from fake. Each improves by beating the
other.

**Conditional** means both networks are also told the emotion:
- Generator: the emotion label becomes a learned 50-number vector, joined to the 100-number noise
  vector → linear layer → 512×4×8 → 4 transposed-convolution blocks (each doubles the size) →
  1×64×128 → tanh. So I can ask for "a sad spectrogram".
- Discriminator: the label becomes a 64×128 map, stacked as a second channel next to the
  spectrogram. Then 4 stride-2 convolutions with **spectral normalisation** and LeakyReLU(0.2),
  then one real/fake score. Spectral normalisation limits how sharply the discriminator can
  change, which keeps training stable.
- Loss: binary cross-entropy. Adam optimiser (lr 0.0002, betas 0.5 / 0.999), batch 64,
  150 epochs. Real labels are 0.9 instead of 1 (one-sided label smoothing), so the discriminator
  does not become over-confident.
- Data are scaled to [-1, 1] with the subset's min and max to match tanh. The min/max are saved so
  generated samples can be scaled back.

**Mode collapse.** The generator may find a few outputs that fool the discriminator and produce
only those, for example nearly identical "angry" images. The fake data then adds little variety.
Signs: sample grids where all 4 examples of an emotion look the same, or a real-vs-fake classifier
that spots fakes easily. The sample grids per fraction are in the results to check this.

**Fairness rule: one GAN per data fraction.** The 25% classifier may only see the 25% real
subset. If its GAN were trained on 100% of the data, knowledge from the other 75% would leak in
through the fake samples, and "GAN helps at 25%" would be unfair. So three GANs are trained, each
on exactly its fraction's real subset. The same rule applies to the filter CNN.

## 7. Confidence filtering (the new part)

For each fraction:
1. Train a **filter CNN** on that fraction's real training data.
2. Generate N fake samples per emotion, where N is 50% of that fraction's real count for the
   emotion.
3. Keep a fake sample only if the filter CNN gives **its intended emotion** a probability at or
   above the threshold.

Bad samples (blurry, collapsed, or looking like a different emotion) are removed, so they cannot
teach the classifier wrong labels.

**Choosing the threshold on validation.** The candidates are 0.6, 0.7 and 0.8. For each one, I
train a quick CNN (25% data, 1 seed, 15 epochs) on real + kept fake data and measure UAR on the
**validation** actors. The best threshold is used everywhere. A higher threshold gives cleaner
but fewer, and less varied, samples. Validation decides the trade-off. Choosing on the test set
would be cheating: the reported test score would then be tuned to that test set.

I also record **the share kept per emotion**, which shows which emotions the GAN generates
convincingly. I also run a **real-vs-fake check**: a small CNN is trained to separate real from
synthetic spectrograms, and its accuracy on held-out samples is reported. About 50% means the
fakes are hard to tell apart; close to 100% means they are easy to spot.

## 8. The main experiment

2 models × 3 fractions (25/50/100%) × 4 conditions × 3 seeds = **72 runs**.

| Condition | Training data |
|---|---|
| none | real subset, no augmentation |
| aug | real subset + SpecAugment/noise/shift |
| aug+gan_all | real subset + all GAN samples, with augmentation |
| aug+gan_filtered | real subset + only filtered GAN samples, with augmentation |

Each run is evaluated on the CREMA-D test actors and on RAVDESS. Results go into
`results/runs.csv` one row at a time. If Kaggle stops, a re-run skips finished runs. A time guard
stops before 11 hours, so Kaggle's 12-hour limit never cuts a run in the middle of writing.

## 9. Metrics

**UAR (unweighted average recall)** is the main metric. For each emotion, recall is the share of
its clips that were classified correctly. UAR is the plain average of the 6 recalls. Every
emotion counts equally, however many clips it has.

**Weighted accuracy (WA)** is ordinary accuracy, the share of all clips that are correct.
Frequent classes dominate it. A model that is good at common emotions and bad at a rare one
can still have high WA, but UAR exposes the weakness. That is why UAR is standard in speech
emotion recognition.

Also reported: **macro F1**, per-emotion recall, and confusion matrices.

**Seeds and mean ± std.** Neural network results change with random initialisation and data
order. One run can be lucky. With 3 seeds, I report the mean and standard deviation. A difference
smaller than the std should not be trusted. This matters for the hypothesis, which asks for at
least 1 UAR point.

## 10. Cross-corpus drop

Scores on RAVDESS are expected to be clearly lower than on CREMA-D test. The microphones, rooms,
actors, sentences and acting style all differ (this is "domain shift"). The model partly learns
CREMA-D-specific cues. The drop shows how well it generalises. A good augmentation method should
also reduce the drop.

**Same-energy confusion.** Emotions with similar loudness and arousal sound alike. High energy:
anger, happy, fear. Low energy: sad, neutral. I count RAVDESS errors inside the same energy group
(for example anger → happy) and across groups (for example anger → sad). If most errors are
same-energy, the model has learned arousal well but not finer differences such as valence
(pleasant or unpleasant).

## 11. Explaining the models

- **Grad-CAM (CNN):** take the gradient of the predicted emotion's score with respect to the last
  convolution layer. Average it per channel to get channel importance, then take the weighted sum
  of the feature maps (negatives removed). This gives a heatmap of the time-frequency regions
  that pushed the decision. The demo collapses it to 32 time buckets ("where the model listened").
- **Attention weights (CRNN):** plotted over time on top of the spectrogram.

## 12. Export, ONNX and the NPU

- **ONNX** is a standard file format for neural networks. One file runs in ONNX Runtime on
  Windows, Linux, phones and the web, without PyTorch. I export the best CNN (best validation
  UAR) with opset 17 and a dynamic batch size. Then I check that ONNX Runtime and PyTorch give
  the same outputs (max difference below 0.0001).
- **NPU:** the Snapdragon X laptop has a Hexagon neural processing unit. It is built for neural
  network maths, so it is fast and uses little power. ONNX Runtime's **QNN execution provider**
  sends the model there (`QnnHtp.dll`, with fp16 allowed). If that is not available, the demo
  falls back to ONNX Runtime on the CPU, and then to PyTorch on the CPU. The badge shows which
  one ran.
- The demo cuts recordings of up to 30 s into 3-second windows, the same size as training. It
  classifies each window and averages the probabilities.

## 13. 25 likely viva questions

1. **Why split by actor rather than randomly?** A random split puts the same voices in train and
   test. The model can then recognise the speaker, not the emotion, and scores look better than
   they really are. Splitting by actor tests on new people.
2. **Why UAR instead of accuracy?** UAR weights every emotion equally, so a model cannot look good
   by doing well only on frequent classes. It is the standard metric in this field.
3. **Why log-mel spectrograms and not raw audio?** They are compact (64×128), match human pitch
   and loudness perception, and work well with small CNNs on a few thousand clips. Raw-waveform
   models need much more data.
4. **Why 3-second windows?** Most CREMA-D clips are 2–3 s long. A fixed size lets us batch the
   data and use the same input shape for every model. Longer audio is handled in the demo by
   averaging over windows.
5. **Why is normalisation computed on training data only?** Validation or test statistics would
   leak information about the evaluation data into training.
6. **What does SpecAugment do?** It blanks random frequency bands and time stretches, so the model
   cannot depend on one narrow cue. This is cheap regularisation.
7. **Difference between LSTM and GRU?** An LSTM has 3 gates and a memory cell. A GRU has 2 gates and
   no separate cell. A GRU has fewer parameters and is often just as good on short sequences.
8. **Why add attention to the CRNN?** Emotion is often concentrated in a few moments. Attention
   weights those moments more than a plain average does, and the weights can be inspected.
9. **Why might the Transformer do worse?** It has weak built-in assumptions and must learn
   structure from data. A few thousand clips are not enough, especially at 25%.
10. **What is a conditional GAN?** A GAN where the generator and the discriminator both receive
    the class label, so you can ask for a sample of a chosen emotion.
11. **Why spectral normalisation in the discriminator?** It limits how sharply the discriminator
    can change. This stabilises GAN training and reduces exploding or vanishing gradients.
12. **What is mode collapse and how would you notice it?** The generator produces only a few
    near-identical outputs. You see it in identical-looking sample grids and in high real-vs-fake
    accuracy.
13. **Why one GAN per data fraction?** So the 25% experiment never benefits, through fake data,
    from real data it is not allowed to see. Otherwise the comparison is unfair.
14. **How does confidence filtering work?** A CNN trained on the same real subset scores each fake
    sample. We keep the sample only if the CNN's probability for its intended emotion is at or
    above the threshold.
15. **Why choose the threshold on validation and not test?** Tuning on test makes the test score
    optimistic, because the test set has then been used to make a decision. Validation exists
    for decisions.
16. **Isn't the filter biased towards samples the classifier already finds easy?** Partly, yes.
    Filtering trades variety for label correctness, so very strict thresholds may keep only
    "easy" samples. That is why the threshold is chosen by validation UAR and why the share kept
    per emotion is reported.
17. **What does the real-vs-fake accuracy tell you?** How easy synthetic samples are to tell apart
    from real ones. About 50% means realistic; close to 100% means easy to spot. Easy-to-spot
    samples can still help as regularisation, but less.
18. **Why 3 seeds and mean ± std?** Training is random. One run can be lucky. The std shows
    whether a difference is larger than run-to-run noise.
19. **Why do scores drop on RAVDESS?** Domain shift: different actors, sentences, microphones and
    acting style. The drop measures generalisation beyond the training corpus.
20. **What is "same-energy confusion"?** Errors between emotions of similar arousal, such as anger
    and happy, or sad and neutral. Many such errors mean the model captures arousal but not
    finer differences.
21. **How do you know the demo computes the same features as training?** The demo uses the saved
    librosa mel matrix and a numpy STFT with the same settings. A unit test compares the two on
    test signals.
22. **What is Grad-CAM showing?** Which time-frequency regions most increased the predicted
    emotion's score, computed from gradients at the last convolution layer.
23. **Why export to ONNX?** It gives one portable file that runs without PyTorch and can use
    hardware accelerators such as the Snapdragon NPU through ONNX Runtime.
24. **What is the NPU and why use it?** A neural processing unit, a chip built for neural network
    maths. It gives fast, low-power inference on the laptop. The demo falls back to the CPU if it
    is not available.
25. **What would you do next?** Diffusion models for better synthetic data, Hindi and other
    Indian-language datasets, and tracking emotion over time in long calls instead of averaging.
