# Needle Tracking & GTSAM Integration

This repository contains code and data for needle tracking using stereo vision and advanced optimization, leveraging the GTSAM library for smoothing and mapping. It includes Python scripts for dataset preparation, pose estimation, filtering, and results analysis, as well as a local copy of the GTSAM C++ library (with Python/Matlab wrappers).

## Repository Structure

- `needle_tracking.py`, `needle_tracking_static.py`: Main scripts for dynamic/static needle tracking, stereo pose estimation, and optimization.
- `dataset/`: Scripts and data for extracting frames, filtering images, and preparing keypoints. Contains both static and dynamic datasets.
- `camera_calibrations/`: Camera calibration files (`.npz`) for stereo setup.
- `results/`: Scripts and output files for displaying and analyzing tracking results.

## Getting Started

1. **Install dependencies**:
   - Python: `numpy`, `opencv-python`, `matplotlib`, `quaternion`, `scipy`, `pandas`, `tqdm`, `Pillow`
   - C++: See `gtsam/INSTALL.md` for GTSAM build requirements (CMake, Boost, etc.)
2. **Prepare datasets**:
   - Use `dataset/extract_frames.py` to extract frames from stereo videos.
   - Use `dataset/image_filter.py` to interactively filter images.
   - Use `dataset/prepare_keypoints.py` to generate and transform keypoints for pose estimation.
3. **Run tracking**:
   - Execute `needle_tracking.py` or `needle_tracking_static.py` for pose estimation and optimization.
   - Results are saved in `results/` and can be visualized with `results/display_results.py`.

## Key Concepts & Workflows

- **Stereo Vision**: Uses left/right camera frames and calibration data to estimate 3D needle pose.
- **Pose Estimation**: Combines PnP (Perspective-n-Point) and chordal averaging of quaternions for robust pose fusion.
- **Optimization**: On-manifold optimization using GTSAM for smoothing and mapping.
- **Data Preparation**: Scripts automate frame extraction, filtering, and keypoint generation for both static and dynamic datasets.
- **Results Analysis**: Scripts in `results/` compute and display translation/rotation errors for different methods and configurations.

## GTSAM Library

- See `gtsam/README.md` and `gtsam/INSTALL.md` for build and usage instructions.
- Supports advanced factor graph optimization, IMU preintegration, and more.

## Example Usage

```bash
python dataset/extract_frames.py
python dataset/image_filter.py
python dataset/prepare_keypoints.py
python needle_tracking.py
python results/display_results.py
```

## License

- GTSAM: BSD License (see `gtsam/LICENSE`)

## References
- [GTSAM Documentation](https://github.com/borglab/gtsam)
- [Factor Graphs for Robot Perception](http://www.cs.cmu.edu/~kaess/pub/Dellaert17fnt.pdf)
