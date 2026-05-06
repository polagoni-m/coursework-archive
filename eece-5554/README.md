# EECE 5554 — Robotic Sensing & Navigation

> 5 lab projects, Fall 2024, Northeastern University. Hands-on with the actual
> sensors that show up in mobile-robot stacks: GPS, IMU, magnetometer, camera.

The course final project (RTAB-Map SLAM onboard the COBRA snake-inspired
robot) is a separate repo: [**cobra-rtab-slam**](https://github.com/polagoni-m/cobra-rtab-slam).

---

## Projects

### [01 — GPS Driver Setup](./01-gps-driver)

Wrote a custom ROS 2 device driver to parse `$GPGGA` NMEA messages from a GPS
puck. Established the data infrastructure that downstream localization labs
build on. The struct checker validates message schema correctness.

**Stack:** ROS 2 · Python · NMEA parsing
**Files:** [`LAB1_ROS2_Struct_Checker.py`](./01-gps-driver/LAB1_ROS2_Struct_Checker.py) · [`report/`](./01-gps-driver/report)

### [02 — Real-Time Kinematic GPS](./02-rtk-gps)

Field-deployed an RTK GPS pipeline. Compared centimeter-level RTK fix
performance against standard GPS in static and walking trajectories.
Hardware-deployment lab — the deliverable is the analysis in the report.

**Stack:** RTK GPS · ROS 2 · field data collection
**Files:** [`report/Lab2_Description.pdf`](./02-rtk-gps/report/Lab2_Description.pdf)

### [03 — IMU Noise Characterization](./03-imu-allan)

Collected 5 hours of stationary IMU data; computed **Allan Deviation** to
extract White Noise (N), Rate Random Walk (K), and Bias Instability (B).
Validated against the VN-100 datasheet. The MATLAB code in `analysis/`
performs Allan variance computation and noise model fitting.

**Stack:** IMU · MATLAB · Allan variance · noise modeling
**Files:** [`analysis/AllanDeviation.m`](./03-imu-allan/analysis/AllanDeviation.m) · [`analysis/IMUdataAnalyze.m`](./03-imu-allan/analysis/IMUdataAnalyze.m) · [`report/LAB3_Report.pdf`](./03-imu-allan/report/LAB3_Report.pdf)

### [04 — Navigation with IMU & Magnetometer](./04-imu-magnetometer)

Calibrated magnetometer (hard / soft iron correction); fused yaw from
gyroscope and magnetometer; estimated forward velocity from accelerometer.
EKF-based dead reckoning trajectory. The `matlab/` folder has the three core
estimation scripts; `plots/` has the full analysis output.

**Stack:** EKF · sensor fusion · MATLAB · magnetometer calibration
**Files:** [`matlab/LAB4_Yaw_Estimate.m`](./04-imu-magnetometer/matlab/LAB4_Yaw_Estimate.m) · [`matlab/LAB4_Forward_Velocity.m`](./04-imu-magnetometer/matlab/LAB4_Forward_Velocity.m) · [`matlab/LAB4_Dead_Reckoning.m`](./04-imu-magnetometer/matlab/LAB4_Dead_Reckoning.m) · [`report/LAB4_Report.pdf`](./04-imu-magnetometer/report/LAB4_Report.pdf)

### [05 — Camera Calibration & Photomosaicing](./05-photomosaicing)

Calibrated phone camera intrinsics; built a feature-based photomosaicing
pipeline using SIFT/ORB matching and homography estimation across
overlapping panoramic views. Both Python and MATLAB implementations.

**Stack:** OpenCV · SIFT · ORB · Harris corners · homography
**Files:** [`src/Main.py`](./05-photomosaicing/src/Main.py) · [`src/WorkingSIFT.py`](./05-photomosaicing/src/WorkingSIFT.py) · [`src/Harris+ORB.py`](./05-photomosaicing/src/Harris+ORB.py) · [`src/panoramaCreator.m`](./05-photomosaicing/src/panoramaCreator.m) · [`report/LAB5_Notebook.pdf`](./05-photomosaicing/report/LAB5_Notebook.pdf)
