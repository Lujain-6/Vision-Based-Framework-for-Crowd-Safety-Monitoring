# Vision-Based Framework for Crowd Safety Monitoring

A computer vision framework that detects warning indicators in crowded environments such as the Grand Mosque, to support human review. It consists of research prototypes; its outputs are screening cues, not medical diagnoses or safety clearances.

## Tracks

| Track | What it detects | Main tools |
| --- | --- | --- |
| [Facial Indicators](facial-indicators/) | Droop/asymmetry, pain-like expressions, redness/pallor, heavy breathing | MediaPipe, OpenCV, NumPy |
| [Behaviour & Gait](behaviour-gait/) | Falls, abnormal gait, running, wrong-way movement and other behaviours | YOLO, BoT-SORT, ViTPose+, CNN-LSTM, BiGRU |
| [Crowd Motion & Obstacles](crowd-motion-obstacles/) | Counter-flow, crowd density, speed, stationary obstacles | DIS Optical Flow, YOLOv8s, ByteTrack |
| [Wet Floor Detection](wet-floor-detection/) | Suspected wet areas, weather, experimental safety score | OWL-ViT, YOLOE, Transformers |

## 1. Facial Indicators

A rule-based prototype that compares face measurements with the person's own baseline and estimates breathing rate from shoulder movement.

- **Face Landmarker:** 478 3D landmarks and 52 expression scores.
- **Pose Landmarker (lite):** shoulder points for breathing rate.

| Indicator | Rule |
| --- | --- |
| Droop / asymmetry | Measurement above a set limit |
| Pain-like expression | Pain score and brow lowering both rise above baseline |
| Redness / pallor | Colour change beyond ±2.5 while lightness is stable |
| Heavy breathing | Sustained mouth opening and/or more than 24 breaths per minute |

**Limitation:** most thresholds were set manually and are not clinically validated.

## 2. Behaviour & Gait

### Pipeline

1. Person detection with a fine-tuned YOLO11x detector.
2. Tracking with BoT-SORT and OSNet appearance features.
3. Object detection (wheelchairs, umbrellas, bottles, cups) with YOLO-World.
4. Pose estimation (17 keypoints) with ViTPose+ Large.
5. Movement analysis: joint angles, torso angle, leg swing, speed and direction.
6. Classification using rules, supported by a fall model (BiGRU with attention) and a gait model (CNN-LSTM).
7. Output: annotated video, tracking IDs, alert and entry/exit counts, and an NPZ file.

**Classes:** falling, lying, lying after fall, abnormal gait, running, wrong-way, standing, walking, sitting, bowing, prostration, wheelchair use, pushing, raised hands, supplication, drinking and stoning.

The system works offline on recorded video.

### Data

| Task | Data | Size |
| --- | --- | --- |
| Gait analysis | GAVD, YouTube and Topham videos | 254 videos (64 normal, 190 abnormal) |
| Fall detection | CAUCAFall | 100 videos, 10 participants |
| Person detection | Grand Mosque frames (not public) | 20 validation images, 600 labelled people |

### Results

**Fall detection** (CAUCAFall, 5 folds grouped by participant)

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| **BiGRU (selected)** | 97.00% | 94.34% | 100.00% | 97.09% |
| CNN-BiGRU | 95.00% | 92.45% | 98.00% | 95.15% |
| ST-GCN | 86.00% | 84.62% | 88.00% | 86.27% |

The rule for breaking ties when choosing the alarm window was changed after a first cross-validation run (BiGRU accuracy was then 92.00%). The figures evaluate the model alone, without the other pipeline rules.

**Gait abnormality detection** (5 video-level folds, 3 seeds)

| Model | Accuracy | Balanced accuracy | AUC |
| --- | --- | --- | --- |
| **CNN-LSTM (selected)** | 90.7% | 0.886 | 0.952 |
| TSN-pose | 88.7% | 0.881 | 0.951 |
| SlowFast-pose | 88.1% | 0.874 | 0.945 |

### Limitations

- Occlusion and crowd density affect detection, pose and tracking.
- Gait classes are imbalanced, and almost all normal videos come from YouTube.
- Fall data are acted, indoors, with one person at a time.

### Environment

Python 3.11.15, PyTorch 2.6.0 (CUDA 12.4), Ultralytics 8.4.254, BoxMOT, Transformers, OpenCV, NumPy, pandas. Tested on an NVIDIA RTX 3060 (12 GB).

## 3. Crowd Motion & Obstacles

A scene-level pipeline that does not use pose estimation.

- **Wrong-way:** direction differs by 120° or more from the lane's dominant flow, at 1.3 px/frame or more, over 4 frames.
- **Density:** Low (< 30%), Medium (30% to < 70%), High (≥ 70%).
- **Speed:** median speed in px/s.
- **Stationary obstacles:** bags, suitcases, benches and chairs that stay still for 2 seconds or more.
- **Smoothing:** EMA (0.40) and 4-frame persistence.

| Metric | Clip 1 | Clip 2 | Clip 3 |
| --- | --- | --- | --- |
| Frames | 529 | 453 | 617 |
| People tracked | 165 | 144 | 223 |
| Average density | 26.0% | 58.0% | 58.5% |
| Maximum density | 48.6% | 74.3% | 77.1% |
| Average speed (px/s) | 51.6 | 34.5 | 71.5 |
| Wrong-way alerts | 14 | 44 | 40 |
| Stationary obstacles | 0 | 4 | 0 |

Alerts were checked qualitatively against the annotated videos.

## 4. Wet Floor Detection

- **Images:** OWL-ViT text-prompted detection (threshold 0.10).
- **Video:** YOLOE detection and segmentation (`yoloe-26s-seg.pt`, confidence 0.25, image size 640).
- **Weather:** image classification of one frame every 2 seconds.
- **Safety score:** `min(100, weather_points + 40 if water is detected)`.

| Score | Label |
| --- | --- |
| 70–100 | High Caution |
| 35–69 | Moderate Caution |
| Below 35 | Lower Estimated Risk |

**Limitations:** reflections and shadows may look like water, detection accuracy has not been measured against ground truth, and the score weights are not scientifically validated.

## Repository Structure

```
├── README.md
├── facial-indicators/
├── behaviour-gait/
├── crowd-motion-obstacles/
└── wet-floor-detection/
```

## Acknowledgement

Grand Mosque video data used in the Behaviour & Gait track were obtained from The Custodian of the Two Holy Mosques Institute for Hajj and Umrah Research.
