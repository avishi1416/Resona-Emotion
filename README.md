# Resona: Speech Emotion Recognition on Unseen Speakers, from GAN-Augmentation Research to a Live Demo

Resona listens to a few seconds of someone speaking and says which of six emotions is in their
voice: **anger, disgust, fear, happy, neutral or sad**. It listens to *how* something is said
(tone, pitch, energy, rhythm), not to the words.

**Try it live: https://avishimehrotra-resona-emotion.static.hf.space.** Press the mic, speak for
a few seconds, and see the emotion and its probability. It runs in your browser, so your voice
never leaves your device. The first visit downloads the model (about 117 MB).

The project has two parts:

1. **Research.** Can fake training data made by a GAN help a model recognise emotions in voices
   it has never heard, when real data is scarce? Five deep learning models, a conditional GAN, a
   quality filter for the fake data, and 72 controlled training runs.
2. **Product.** Research models trained on studio recordings failed on real laptop microphones.
   We found out why, tried two fixes, and ended with a pretrained speech model (emotion2vec+)
   that works on real voices. That model powers the live demo.

---

## Contents

- [Key results at a glance](#key-results-at-a-glance)
- [Part 1: the research](#part-1-the-research)
  - [Research question and gap](#research-question-and-gap)
  - [Data and a fair test](#data-and-a-fair-test)
  - [How the audio is turned into model input](#how-the-audio-is-turned-into-model-input)
  - [The five deep learning models](#the-five-deep-learning-models)
  - [Fake data: conditional GAN + confidence filter](#fake-data-conditional-gan--confidence-filter)
  - [The experiment](#the-experiment)
  - [Results](#results)
  - [Findings](#findings)
- [Part 2: making it work on real voices](#part-2-making-it-work-on-real-voices)
- [How the live demo works](#how-the-live-demo-works)
- [Run it yourself](#run-it-yourself)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Future work](#future-work)
- [Credits](#credits)

---

## Key results at a glance

All scores are **UAR** (unweighted average recall): the accuracy for each emotion, averaged over
the six emotions, so every emotion counts equally. Guessing at random gives 16.7%. All tests use
speakers the models **never heard during training**.

| What | Result |
|---|---|
| Best research model | **CRNN-GRU**: 67.6% (baseline), **67.8% ± 2.1** with augmentation + filtered GAN data |
| Does filtered GAN data beat unfiltered GAN data? | Yes for CRNN-GRU with 50% (+2.3) and 100% (+1.4) of the data; **no** with 25% |
| Are the GAN samples realistic? | No. A simple classifier told real from fake **100%** of the time |
| Same models on a different dataset (RAVDESS) | Accuracy falls from about 60% to about 30% |
| Live demo model (emotion2vec+), through a simulated laptop mic | **54.4%**, vs 29.0% for the research CNN |

---

## Part 1: the research

### Research question and gap

Emotion datasets are small, because every clip has to be recorded by an actor and labelled. A
popular idea is to train a **GAN** to make extra, synthetic training examples. Earlier GAN studies
for speech emotion recognition usually:

- used **one small dataset and one model**,
- did not make sure the **test speakers were unseen** (so the model could just learn voices),
- did not vary **how much real data** was available,
- did not test on a **second dataset** (cross-corpus), and
- used **every GAN sample**, with no quality control.

Resona addresses all five. **Hypothesis:** GAN samples that pass a quality filter help more than
unfiltered GAN samples, by at least 1 UAR point, most clearly when real data is scarcest (25%).

### Data and a fair test

- **CREMA-D:** 7,442 clips from 91 actors saying 12 fixed sentences in six emotions. Used for
  training and testing.
- **RAVDESS:** a different dataset (different actors, studio and sentences). Never used in
  training, only to test how well the models carry over to new recording conditions.

The CREMA-D split is **by actor**, not by clip: 64 actors for training, 13 for validation and 14
for testing. No test voice is ever heard in training, so a model cannot score well just by
recognising voices.

**No peeking.** Model choices (best models, filter threshold, early stopping) use only the 13
validation actors. The 14 test actors and RAVDESS were used once, for the final numbers.

### How the audio is turned into model input

Each clip is resampled to 16 kHz and cut or padded to 3 seconds. It is then turned into a
**log-mel spectrogram**: a 64 × 128 picture of the sound, where the x-axis is time, the y-axis
is pitch (64 frequency bands spaced the way human hearing works), and brightness is loudness.
Emotion shows up in this picture. Anger is loud and bright across many frequencies, sadness is
quiet and low, and happy speech has a lively, varied pitch.

During training, **standard augmentation** makes small random changes so the models do not
memorise: SpecAugment (blanking out random time and frequency strips), added noise and time
shifts.

### The five deep learning models

All five were trained in the same way on the same input, so the comparison is fair.

| Model | How it works, in plain words | Test UAR |
|---|---|---|
| **MLP** | Flattens the spectrogram into one long list of numbers and passes it through fully connected layers. It ignores the picture's structure, so it is the simple baseline. | 42.3 |
| **CNN** | Convolutional layers slide small filters over the spectrogram to find local patterns (a pitch rise, a burst of energy), then combine them. | 57.5 |
| **CRNN-LSTM** | A CNN finds the patterns, then a **bidirectional LSTM** reads them in time order, forwards and backwards. **Attention** then decides which moments matter most. | 66.1 |
| **CRNN-GRU** | The same, with a **GRU**: a simpler recurrent unit that trains faster and needs less data. **Best research model.** | **67.6** |
| **Transformer** | Self-attention compares every moment of the clip with every other moment, with no recurrence. | 60.9 |

(Baseline, 100% of the data, seed 0, CREMA-D test actors.)

**Lesson:** models that follow **how the voice changes over time** (CRNN-GRU and CRNN-LSTM) beat
models that look at the whole picture at once. Emotion is in the movement of pitch and energy,
not in a single moment. The Transformer would probably need far more data to catch up.

The two best models by **validation** score, CRNN-GRU and CRNN-LSTM, went on to the main
experiment.

### Fake data: conditional GAN + confidence filter

- **Conditional DCGAN.** A generator learns to draw fake spectrograms *for a chosen emotion*
  ("make me an angry one"), while a discriminator learns to tell real from fake. They improve by
  competing. One GAN was trained for each amount of real data (25%, 50% and 100%), on training
  actors only.
- **Confidence filter (the new part).** A separate CNN, trained on the same real data, checks
  every fake sample. A sample is kept only if this CNN is at least *t* confident it shows the
  intended emotion. *t* was chosen from 0.6, 0.7 and 0.8 on the validation actors; 0.8 won.
- **Realism check.** A real-vs-fake classifier measures how easy the fake samples are to spot
  (50% = cannot tell them apart, 100% = always spots them).

### The experiment

Every combination was trained **3 times with different random seeds**:

- **2 models:** CRNN-GRU, CRNN-LSTM
- **3 amounts of real data:** 25%, 50%, 100% of the training actors' clips
- **4 training conditions:**
  1. `none`: real data only
  2. `aug`: real data + standard augmentation
  3. `aug+gan_all`: + every GAN sample
  4. `aug+gan_filtered`: + only the GAN samples that passed the filter

That is 2 × 3 × 4 × 3 = **72 training runs**, on a free Kaggle GPU (about 6 hours).

```mermaid
flowchart LR
    A[CREMA-D clips] --> B[Split by actor<br/>64 / 13 / 14]
    R[RAVDESS clips] --> F
    B --> F[3 s, 16 kHz<br/>log-mel 64x128]
    F --> T1[Baseline: MLP, CNN,<br/>CRNN-LSTM/GRU, Transformer]
    T1 --> S[Top-2 models<br/>by validation UAR]
    F --> SUB[Real subsets<br/>25% / 50% / 100%]
    SUB --> G[Conditional DCGAN<br/>one per subset]
    SUB --> FC[Filter CNN<br/>one per subset]
    G --> FC
    FC --> K["Keep samples with<br/>P(intended emotion) ≥ 0.8"]
    S --> X[Main grid: 2 models x 3 fractions<br/>x 4 conditions x 3 seeds]
    SUB --> X
    K --> X
    X --> E[CREMA-D test actors<br/>+ RAVDESS cross-corpus]
    E --> O[Tables, figures, RESULTS.md]
```

### Results

Full tables: [RESULTS.md](RESULTS.md).

**Average over both models, all data amounts and seeds (UAR %):**

| Training condition | CREMA-D test (unseen actors) | RAVDESS (unseen dataset) |
|---|---|---|
| Real data only | 59.6 | 29.1 |
| + standard augmentation | 61.3 | **32.0** |
| + all GAN samples | 61.5 | 27.7 |
| + filtered GAN samples | **61.8** | 29.9 |

**CRNN-GRU, mean ± std over 3 seeds (CREMA-D test UAR %):**

| Real data | none | aug | aug + all GAN | aug + filtered GAN |
|---|---|---|---|---|
| 25% | 57.0 ± 1.4 | **60.0 ± 1.2** | 58.9 ± 1.4 | 57.0 ± 2.6 |
| 50% | 59.0 ± 1.7 | 59.1 ± 3.7 | 61.1 ± 1.1 | **63.4 ± 0.3** |
| 100% | 65.3 ± 1.8 | 67.0 ± 0.6 | 66.4 ± 1.7 | **67.8 ± 2.1** |

**How many GAN samples passed the filter, and how realistic they were:**

| Real data | GAN samples kept | Real-vs-fake classifier accuracy |
|---|---|---|
| 25% | 2 of 656 (0.3%) | 100% |
| 50% | 112 of 1,311 (8.5%) | 100% |
| 100% | 273 of 2,622 (10.4%) | 100% |

![Bar chart of Table 2](results/figures/table2_bars.png)

### Findings

1. **Standard augmentation is the most reliable win.** On average it adds +1.7 points on unseen
   CREMA-D actors and +2.9 on RAVDESS.
2. **Filtering GAN data helps, but only when there is enough real data.** For CRNN-GRU, filtered
   beats unfiltered GAN data by **+2.3** points at 50% and **+1.4** at 100%. The best result
   overall is CRNN-GRU + augmentation + filtered GAN data at 100% (**67.8%**). For CRNN-LSTM the
   CREMA-D differences are under 1 point. Most differences are about the size of the seed-to-seed
   variation, so they are **suggestive, not conclusive**.
3. **The hypothesis fails at 25% data.** With so little data, the GAN was poor, and the filter
   kept only 2 of 656 samples. So "filtered" was effectively "augmentation only".
4. **Filtering protects cross-dataset performance.** Unfiltered GAN data *hurts* on RAVDESS (27.7
   vs 32.0). Filtering removes most of that harm (29.9). Bad fake samples teach the model
   CREMA-D-specific mistakes.
5. **The GAN is the bottleneck, not the filter.** A simple classifier spotted every fake sample.
   A better generator (for example a diffusion model) is the clear next step.
6. **A new dataset is much harder.** Accuracy falls from about 60% to about 30% on RAVDESS. There
   the models call almost everything happy or neutral (79% of sad clips became neutral). Models
   trained on one studio's actors do not carry over well. This finding led directly to Part 2.

<details>
<summary>More figures</summary>

![Training curves](results/figures/training_curves.png)
![Confusion matrices](results/figures/confusion_best.png)

</details>

> **Data recovery note.** The Kaggle session ended before `runs.csv` was saved. The 72 runs were
> recovered from the notebook log (`python -m resona.final_results resona.ipynb`), so per-emotion
> recall for the grid runs is missing. The code produces it on a complete run.

---

## Part 2: making it work on real voices

The first demo used the research CNN, and it **failed on real people talking into a laptop**.
Normal speech came out as "disgust", and a happy birthday song came out as "sad" or "fear". We
tested why on the 14 unseen test actors, by passing their clips through a **laptop-microphone
simulator** (room echo, cheap-mic band limits, background noise, random volume):

- **Room echo** pushed almost every answer to *disgust*: 104 of 252 test clips.
- **Background noise** pushed answers to *sad* and *fear*.
- **Browser audio processing** (noise suppression, auto-volume) changed the voice further.
- The models had only ever heard **91 actors in one studio**, which is the same domain-shift
  problem as Finding 6.

**What we tried:**

| Approach | Clean test clips | Through simulated laptop mic | Kept? |
|---|---|---|---|
| Research CNN (Part 1) | 46.0% | 29.0% | No |
| CNN fine-tuned on mic-simulated audio (`resona/robust_demo.py`) | 59.9% | 51.6% | No |
| **emotion2vec+ base**, a pretrained speech model | **88.1%** | **54.4%** | **Yes** |

Also tested: ResNet18 on spectrograms (dropped, because it is an image model and has the same
spectrogram problem) and WavLM with a trained head (dropped, too slow to train on a laptop CPU).

**Why emotion2vec+ works better.** It is a **self-supervised Transformer** (data2vec style). It
was first trained on a very large amount of real speech without labels, learning what voices
sound like in general. It was then fine-tuned to recognise emotions on a large, varied
collection of emotional speech. It reads the **raw sound wave** directly, with no spectrogram
step, and has heard far more speakers, microphones and rooms than our 64 training actors. **The
amount and variety of data a model has heard mattered more than the model design.** This is why
pretrained models are the standard choice for real-world speech today.

It also fails more gracefully. When unsure it tends to answer *neutral*, so normal speech comes
out as neutral or happy instead of disgust. Its weak spot is **fear**, which is often read as sad
through the microphone (19% recall).

> **Honesty note.** emotion2vec+ was trained by its authors on a large mix of emotion datasets,
> and we could not confirm that CREMA-D was left out. Its 88.1% on clean CREMA-D clips may
> therefore be flattering, and it is **not** a fair comparison with the Part 1 models. The
> simulated-microphone result and your own voice are the better guides. The research results
> in Part 1 are unaffected.

**Other fixes in the demo:**

- **Clean-up before the model** (`prepare_wav` in `demo/features.py`): cut leading and trailing
  silence, then set the speech to a fixed loudness, so quiet and loud speakers are treated the
  same. If no voice is found, it says "No voice detected" instead of guessing.
- **Microphone settings:** the browser's noise suppression, echo cancellation and automatic
  gain are turned off (`demo/static/app.js`), because they reshape the voice.

---

## How the live demo works

```mermaid
flowchart LR
    M[Microphone<br/>browser processing off] --> R[Resample to 16 kHz]
    R --> P[Trim silence,<br/>fixed speech loudness]
    P --> E[emotion2vec+ base<br/>ONNX int8, in the browser]
    E --> O[Probabilities for<br/>6 emotions]
```

- The model is exported to ONNX and compressed to 8-bit weights for its matrix multiplications
  (`demo/export_e2v.py`). This makes it 117 MB, and it gave the same answer as the original model
  on 25 of 25 test clips.
- It runs in the visitor's browser with **ONNX Runtime Web**, so no server is needed and the
  audio never leaves the device. The site is a free Hugging Face static Space.
- **Speed.** The Space sends cross-origin isolation headers, so the model can use all CPU cores,
  and it runs in a background worker, so the page never freezes. For a 10-second recording on a
  Snapdragon laptop, the time to a result fell from 20 s (page frozen) to under 3 s. The first
  visit takes about 30 s to download the model.
- The Python clean-up code is ported line by line to JavaScript (`demo/static/browser_model.js`).
  A test checks that both give the same output.

---

## Run it yourself

### Local demo

```
pip install -r requirements-demo.txt
pip install torch funasr omegaconf hydra-core kaldiio torch_complex jaconv jamo sentencepiece tensorboardX pytorch_wpe editdistance
uvicorn demo.server:app --port 8000
```

Open http://localhost:8000 in Chrome or Edge and allow the microphone. emotion2vec+ downloads
from Hugging Face on first start. Set `RESONA_MODEL=cnn` to use the research CNN instead; it
also shows a Grad-CAM heatmap of where in the spectrogram the CNN listened. Details:
[demo/README.md](demo/README.md).

### Publish your own copy of the live demo

```
hf auth login
python demo/export_e2v.py                     # writes demo/model/resona_ssl.onnx
python demo/deploy_space.py resona-emotion    # free Hugging Face static Space
```

### Reproduce the research on Kaggle (free GPU, about 6 hours)

Everything runs from [notebooks/resona_kaggle.ipynb](notebooks/resona_kaggle.ipynb).

1. Create a Kaggle notebook, then **File → Import Notebook** and choose `notebooks/resona_kaggle.ipynb`.
   **Add Input** for both datasets: CREMA-D (`ejlok1/cremad`) and RAVDESS
   (`uwrfkaggler/ravdess-emotional-speech-audio`).
2. **Settings → Accelerator → GPU** (T4 or P100), and **Internet → On**.
3. **Save Version → Save & Run All**. Then download `resona_outputs.zip` from the Output tab and
   unzip it here. It adds `RESULTS.md`, `results/` and `export/`.

Set `FAST_DEBUG = True` for a 15-minute test run first. A time guard stops before Kaggle's 12-hour
limit, and a re-run resumes where it stopped.

### Tests (fake data, CPU)

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q tests
```

---

## Repository layout

| Path | What it is |
|---|---|
| `resona/config.py` | every setting and path |
| `resona/data.py`, `features.py` | finding the datasets, the by-actor split, log-mel features |
| `resona/models.py` | MLP, CNN, CRNN (BiLSTM/BiGRU + attention), Transformer |
| `resona/train.py`, `augment.py` | training loop, metrics, SpecAugment / noise / shift |
| `resona/gan.py`, `filter_gan.py` | conditional DCGAN, confidence filter |
| `resona/experiment.py` | baseline, 72-run grid, tables |
| `resona/analysis.py`, `gradcam.py`, `export.py` | figures and RESULTS.md, Grad-CAM, ONNX export |
| `resona/robust_demo.py` | laptop-microphone simulator and CNN fine-tuning (Part 2) |
| `resona/run_all.py` | runs all research stages |
| `notebooks/resona_kaggle.ipynb` | the Kaggle notebook |
| `demo/server.py`, `features.py` | local demo server (emotion2vec+ or CNN) and audio clean-up |
| `demo/export_e2v.py`, `deploy_space.py` | export emotion2vec+ for the browser, publish to Hugging Face |
| `demo/static/` | the web page (plain HTML/CSS/JS, in-browser model code) |
| `docs/VIVA_NOTES.md` | plain-English explanations and likely viva questions |
| `tests/` | pytest tests |

Datasets and model weights are never committed (see `.gitignore`).

---

## Limitations

- **Acted speech.** Both datasets use actors performing emotions on cue with fixed sentences.
  Real conversation is subtler, and mixed emotions are common.
- **Six emotions, English only.** The live model also knows other labels (such as surprised),
  but Resona only uses these six.
- **Fear is the hardest emotion** for the live model through a microphone. It is often mistaken
  for sad.
- **Singing and very short clips** are outside what any of the models were trained on.
- **One actor split** (with 3 seeds). Differences of 1 to 2 points in Part 1 are within the
  seed-to-seed variation.
- **GAN quality.** The fake spectrograms were easy to spot. Passing a confident classifier does
  not prove a sample sounds natural.

## Future work

- **Diffusion models** instead of a GAN, for more realistic synthetic data.
- **Fine-tune the pretrained speech model** on mic-simulated audio, to fix the fear/sad confusion.
- **Hindi and other Indian languages**, to test whether these results carry over.
- **Emotion over time in long calls**: track emotion window by window instead of giving one
  answer, for example to flag when a support call turns angry.

## Credits

- **CREMA-D:** Cao et al., *CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset*, IEEE
  Transactions on Affective Computing, 2014.
- **RAVDESS:** Livingstone & Russo, *The Ryerson Audio-Visual Database of Emotional Speech and
  Song*, PLoS ONE, 2018.
- **emotion2vec+:** Ma et al., *emotion2vec: Self-Supervised Pre-Training for Speech Emotion
  Representation*, 2023. Model: https://huggingface.co/emotion2vec/emotion2vec_plus_base
- **ONNX Runtime Web** runs the model in the browser; **Hugging Face Spaces** hosts the demo.
