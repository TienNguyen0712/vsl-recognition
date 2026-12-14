# Vietnamese Sign Language Recognition from Keypoints

Recognize one of 100 isolated Vietnamese Sign Language words from a short video clip, with a live webcam demo that runs on a laptop CPU.

Each frame is turned into body and hand keypoints by MediaPipe, normalized into a 142-number vector, and a sequence of 30 frames is classified by a bidirectional GRU that returns its top three guesses.

## Results

On the held-out test split of 422 videos, about 4 per word:

| Model | Top-1 | Top-3 |
|---|---|---|
| Logistic Regression on per-feature mean and std, C = 1 | 0.870 | 0.934 |
| Bidirectional GRU, 531k parameters | 0.870 | 0.922 |

With 422 test videos the 95% margin of error is about ±3 points, so the two models are tied. With roughly 20 training videos per word, the limit is the amount of data, not model capacity: the GRU fits the training set almost perfectly while validation accuracy plateaus around 0.81.

On 15 self-recorded webcam clips, 5 words with 3 takes each:

| Attempt | Top-1 | Top-3 |
|---|---|---|
| First recording | 5/15 | 5/15 |
| Same clips, mirrored | 7/15 | 9/15 |
| Re-recorded with the correct hand | 9/15 | 10/15 |

The model is sensitive to handedness. People copying a reference video tend to mirror it and sign with the wrong hand. The 9/15 figure is optimistic: the 5 words were picked because the model does well on them, the re-recording happened after seeing the first results, and there is a single signer.

## Setup

Requires Python 3.13 and a webcam. On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate` instead. The two MediaPipe model files are already in `models`.

## Running the demo

The demo needs `results/gru.pt`, which is not tracked in git. Train it once with the notebooks below, or copy an existing `gru.pt` into `results`.

```powershell
python scripts/demo.py
```

Press Space, wait for the 3-second countdown, then sign one word within 3 seconds. The screen shows the top three words with their confidence. Press `q` to quit. The signer's left hand is drawn in red and the right hand in blue.

To run on a video file instead of the webcam:

```powershell
python scripts/demo.py --video path/to/video.mp4
```

Other options: `--cam` picks the webcam index, `--seconds` changes the recording length, `--model` loads a different checkpoint.

Tips: keep both shoulders and both hands in frame, light your front rather than your back, and sign with the same hand as the reference signer.

## Reproducing the results

Run the notebooks in this order:

| Step | Notebook | Output |
|---|---|---|
| 1 | `01_data.ipynb`: download from Hugging Face, fix labels, drop duplicates, split | `data/meta_clean.csv`, `data/splits.json` |
| 2 | `02_keypoints.ipynb`: extract keypoints for 2,806 videos, analyze missing hands | `data/keypoints.npz` |
| 3 | `04_train.ipynb`: train Logistic Regression and the GRU, evaluate on test | `results/gru.pt` |
| 4 | `03_webcam.ipynb`: score self-recorded webcam clips | webcam results table |

Step 2 takes about 4.8 seconds per video on a CPU and runs in parallel across processes. The split is fixed in `data/splits.json` with seed 42.

To record webcam clips for evaluation, for example 5 words with 3 takes each:

```powershell
python scripts/record.py --person p1 --takes 3 --words nho truong-hoc nghi-ngoi rau chan
```

Clips are saved to `data/webcam/raw` as `person_word_take.mp4`, so labels come from the file name. While recording: Space starts a take, `r` redoes the last take, `s` skips a word, `q` quits.

Run the tests:

```powershell
python -m pytest
```

## Project layout

```
vsl/            shared code
  data.py       label repair, base video id, splitting
  extract.py    MediaPipe inference, left and right hand assignment
  features.py   142-number frame vector, resampling to 30 frames
  models.py     bidirectional GRU classifier
  train.py      training loop with early stopping
scripts/
  demo.py       live webcam or video-file demo
  record.py     webcam recorder with countdown
notebooks/      data exploration, extraction, training, webcam scoring
tests/          14 unit tests
models/         MediaPipe Pose Landmarker lite and Hand Landmarker
web/labels.json the 100 labels
```

## Data processing notes

- Folder names in the dataset archive have broken Vietnamese encoding. Labels are NFC-normalized, then 9 corrupted characters are repaired by re-encoding as Mac Roman and decoding as cp437.
- 1,069 files with a `_1`, `_2` suffix are byte-identical copies of an original. Only the 2,806 originals are kept, and splitting is done by original video id so that no copy leaks into the test set.
- Coordinates are centered on the shoulder midpoint and divided by shoulder width. The x axis is scaled by the frame aspect ratio so that 224×224 dataset videos and 640×480 webcam frames share the same units.
- Left and right hands are assigned to the nearest wrist on the pose skeleton rather than trusting MediaPipe's handedness label.

## Limitations

- The dataset has no signer ids, so the same person may appear in both train and test. Test accuracy may overstate performance on a new signer.
- MediaPipe finds no hand at all in about 17% of frames, mostly when a hand is close to the face.
- The webcam evaluation covers one signer and 15 clips.

Next steps: mirror augmentation during training to remove the handedness dependence, more signers, an independent test set, and an in-browser demo.

## Data and license

Dataset: [ViSignLanguage-Video](https://huggingface.co/datasets/star092304/ViSignLanguage-Video) from PTIT, released under CC-BY-4.0. Videos are not stored in this repository; notebook 01 downloads them into `data`.

Self-recorded webcam clips stay on the author's machine and are not published. Only their scores are reported here.

Built with MediaPipe, OpenCV, PyTorch and scikit-learn.
