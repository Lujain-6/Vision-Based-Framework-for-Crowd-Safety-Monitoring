# Facial Indicators Prototype

A real-time prototype that watches a webcam or a video file of one person and flags possible visual warning signs for a human to check. It runs fully offline on one computer.

> **Research prototype, not a medical device.** It does not diagnose any condition and does not identify anyone. A warning is only a prompt for a person to check.

## What it measures

| Indicator | Based on |
|---|---|
| Facial droop / asymmetry | Mouth-corner height difference, smile, eye-closure and brow asymmetry |
| Pain-like expression | Brow lowering, eye squint, cheek raise, nose wrinkle, upper-lip raise |
| Facial colour change (redness / pallor) | Change in cheek colour (Lab a channel) |
| Heavy breathing | Open mouth (jaw score) and breathing rate from shoulder movement |

All values are measured as **change from a personal baseline** (40 neutral-face frames), averaged over a short time window, and compared with manually set thresholds. There is no machine-learning classifier and no training data.

## How it works

1. OpenCV reads frames from a webcam or a video file.
2. MediaPipe **Face Landmarker** returns 478 face landmarks and 52 blendshape scores.
3. MediaPipe **Pose Landmarker (lite)** returns body landmarks. Only the two shoulder points are used.
4. Quality checks (face size, head turn, cheek lighting) decide whether a frame can be used. Otherwise the status is `UNCERTAIN`.
5. Measurements are compared with the baseline, smoothed, and checked against the thresholds at the top of `demo2.py`.
6. The status, warning labels and live values are drawn on the video.

## Requirements

- Python 3 (3.10 to 3.12 recommended)
- A webcam, or a video file that OpenCV can read
- The libraries in `requirements.txt`
- Two MediaPipe model files (downloaded by `download_models.sh`)

## Setup

```bash
git clone <this-repository-url>
cd <repository-folder>

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

bash download_models.sh           # downloads face_landmarker.task and pose_landmarker_lite.task
```

## Run

```bash
python demo2.py                   # webcam
python demo2.py video.mp4         # video file
```

On macOS, allow the terminal to use the camera when asked.

| Key | Action |
|---|---|
| `C` | Start calibration. Show a neutral face and hold still. |
| `R` | Reset the baseline |
| `Esc` | Quit |

## On-screen status

`NO FACE`, `UNCERTAIN (face small or turned)`, `Press C with a neutral face`, `CALIBRATING`, `NORMAL`, or one or more warnings:
`ASYMMETRY/DROOP?`, `PAIN-LIKE?`, `REDNESS?`, `PALLOR?`, `LIGHT CHANGE (color ignored)`, `MOUTH-OPEN BREATHING?`, `FAST BREATHING?`, `HEAVY BREATHING`.

## Limitations

- Designed for one person at a time, close to the camera, facing it.
- Colour measurements depend on lighting and camera settings. Skin tone and masks or other face coverings were not tested.
- The shoulder breathing rate needs both shoulders in view and a fairly still person for 12 to 20 seconds.
- All thresholds were set by hand. **No accuracy, sensitivity or false-alert rate has been measured**, and the thresholds are not clinically validated.

## Privacy

The program does not save frames, images or video and does not identify people. The baseline is kept in memory only and is lost when the program closes. Do not commit photos or videos of people to this repository.

## Credits

Built with [MediaPipe](https://ai.google.dev/edge/mediapipe) (Face Landmarker and Pose Landmarker), [OpenCV](https://opencv.org/) and [NumPy](https://numpy.org/).
