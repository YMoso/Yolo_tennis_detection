# YOLO Tennis Detection

A computer vision project for tennis video analysis using YOLO, OpenCV, and custom court mapping logic.

The project detects tennis players, tracks the tennis ball, detects court keypoints, and visualizes player/ball movement both on the original video and on a mini-court overlay.

[//]: # (![Demo]&#40;output_video.gif&#41;)
<p align="center">

  <img src="output_video.gif" width="900">

</p>

## Features

- Player detection and tracking using YOLO
- Tennis ball detection and interpolation
- Court keypoint detection
- Player path/trail visualization
- Ball path/trail visualization
- Mini-court overlay
- Player and ball positions projected onto the mini-court
- Ball hit/frame change detection
- Annotated video export

## Installation

Clone the repository:

    git clone https://github.com/your-username/Yolo_tennis_detection.git
    cd Yolo_tennis_detection

Create and activate a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

## Model Weights

Model files are not included in this repository because they can be large.

Place your trained model weights inside the `models/` folder.

Expected structure:

```text
models/
├── yolo26x.pt
├── tennis_ball_model.pt
└── court_keypoints_model.pt
```

Then update the paths in `config/config.py` if needed.

## Input Video

Place your input video inside the `input_video/` folder.

Example:

```text
input_video/input_video.mp4
```

Then make sure the path in `config/config.py` points to the correct file.

## Running the Project

Run:

    python main.py

The annotated output video will be saved to:

```text
output_video/
```

## Configuration

Most paths and constants are stored in:

```text
config/config.py
```

You can configure:

- Input video path
- Output video path
- Model paths
- Whether to read cached tracker stubs
- Mini-court dimensions
- Tennis court constants

## Tracker Stubs

The project can save detection results into pickle files inside `tracker_stubs/`.

This avoids running YOLO every time.

If you change the input video or model, set stub reading to `False` in the config so detections are recalculated.

## Limitations

- Ball detection can be difficult when the ball is blurred, hidden, or very small.
- Mini-court projection depends on the quality of court keypoints.
- When the ball is in the air, its projected mini-court position is only an approximation.
- Player tracking can occasionally switch IDs depending on video quality and occlusions.

## Technologies Used

- Python
- OpenCV
- YOLO / Ultralytics
- NumPy
- Pandas
- PyTorch

## Future Improvements

- Improve ball tracking during occlusions
- Add shot type classification
- Add player speed and distance covered
- Improve mini-court projection using more robust homography
- Add match statistics dashboard
- Add support for different camera angles