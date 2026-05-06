# EECE 5550 — Mobile Robotics

> 5 programming assignments, Spring 2025, Northeastern University. The classical
> mobile-robotics curriculum: kinematics → planning → sensing → mapping → SLAM.

The course final project (GP-guided MPPI navigation) is a separate repo:
[**gp-mppi-navigation**](https://github.com/polagoni-m/gp-mppi-navigation).

Each homework is a self-contained Jupyter notebook with derivations,
implementations, and discussion.

---

## Projects

### [01 — Mobile Robot Kinematics & Control](./01-kinematics)

Differential-drive and Ackermann kinematic models. Forward and inverse
kinematics, velocity controllers, trajectory tracking simulation. The
foundational "what does the robot do when I command this velocity" notebook.

**Stack:** Python · NumPy
**Notebook:** [`EECE5550_HW1.ipynb`](./01-kinematics/EECE5550_HW1.ipynb)

### [02 — Local Planning](./02-local-planning)

Implemented local planners — sampling-based and gradient-based — for
collision-free navigation in obstacle-rich environments. Compares the
trade-offs between completeness, computation time, and path quality.

**Stack:** Python · sampling-based methods · gradient methods
**Notebook:** [`EECE5550_HW2.ipynb`](./02-local-planning/EECE5550_HW2.ipynb)

### [03 — Sensing & Coordinate Frames](./03-coord-frames)

Sensor models, coordinate frame transformations, sensor calibration, and
frame-to-frame transformations for robot localization. Lots of SE(3) algebra
and the basics of multi-sensor data fusion.

**Stack:** Python · SE(3) · sensor models
**Notebook:** [`EECE5550_HW3.ipynb`](./03-coord-frames/EECE5550_HW3.ipynb)

### [04 — Mapping & Localization](./04-mapping-mcl)

Occupancy grid mapping from LiDAR scans; **particle filter localization**
(Monte Carlo Localization) on known maps with motion and measurement models.
This is where the sensor models from HW3 get put to work.

**Stack:** Python · particle filter · MCL · occupancy grids
**Notebook:** [`EECE5550_HW4.ipynb`](./04-mapping-mcl/EECE5550_HW4.ipynb)

### [05 — Simultaneous Localization & Mapping (SLAM)](./05-slam)

Pose graph SLAM: front-end odometry + loop closure detection, back-end
optimization over robot trajectory and landmark positions. Builds directly
on the ideas from HW3 and HW4.

**Stack:** Python · pose graph optimization · loop closure
**Notebook:** [`EECE5550_HW5.ipynb`](./05-slam/EECE5550_HW5.ipynb)
