# Stereo Visual Odometry with Loop Closure (KITTI)

Course project for **Mobile Robotics, IIIT Hyderabad (Monsoon 2024)**.
Team 9: Aayush Bahukhandi, Ayush Kaura, Keerthi.

A stereo visual odometry pipeline evaluated on the KITTI odometry benchmark.

## Pipeline

1. **Calibration** – projection matrices built from KITTI calibration files.
2. **Features** – ORB keypoints and descriptors, ratio-test matching between left and right images. Shi-Tomasi corners + Lucas-Kanade optical flow were also explored for tracking.
3. **Triangulation** – 3D points from stereo disparity (depth = f·b / d).
4. **Pose estimation** – frame-to-frame motion from 3D–2D correspondences with PnP + RANSAC.
5. **Bundle adjustment** – sliding-window optimisation of poses and 3D points with g2o.
6. **Loop closure** – bag-of-words place recognition (DBoW) to detect revisits and correct drift.

## Layout

```
src/lk_tracker.cpp          Lucas-Kanade feature tracker (C++, OpenCV)
scripts/stereo_vo.py        Stereo VO: features, triangulation, PnP
scripts/loop_closure.py     DBoW vocabulary and loop-closure detection
scripts/ba.py               Bundle adjustment with g2o
scripts/stereo_vo_final.py  Final integrated pipeline
misc/                       Result plots and project report
```

## Running

Dependencies: Python 3, OpenCV, NumPy, Matplotlib, pandas, `g2o` Python bindings, `dbow` (Python).

Download the KITTI odometry dataset and place sequences under `data/` (e.g. `data/07/image_0`, `data/07/image_1`).

```
cd scripts
python stereo_vo_final.py
```

C++ tracker:
```
mkdir build && cd build && cmake .. && make && ./OpticalFlow
```

## Results

Estimated trajectories vs ground truth on KITTI sequences are in `misc/`. See `misc/group_9_report.pdf` for details.
