# ME 5374 — Neuromechanical Simulation of Human Movement

> 2 homework projects, Fall 2025, Northeastern University. Simple bipedal
> models, then muscle-driven walkers. Foundation for legged robotics and
> biomechanics research.

The course final project (muscle-driven simulation of human stair gait in
OpenSim) is a separate repo:
[**opensim-stair-gait**](https://github.com/polagoni-m/opensim-stair-gait).

---

## Projects

### [01 — bSLIP Running Model](./01-bslip)

Built a Simscape Multibody **bipedal Spring-Loaded Inverted Pendulum** runner;
ran a nominal simulation; constructed **return maps** to characterize
controller stability across the parameter space.

The SLIP (and bSLIP) model is the workhorse of running-robotics research —
it captures the essential dynamics of bouncing-gait locomotion in just a few
state variables.

**Stack:** MATLAB · Simscape Multibody · return-map analysis
**Files:**
- [`main_1_bSLIP_run.m`](./01-bslip/main_1_bSLIP_run.m) — nominal simulation
- [`main_2_1_build_return_map.m`](./01-bslip/main_2_1_build_return_map.m) — sweep parameters
- [`main_2_2_plot_return_map.m`](./01-bslip/main_2_2_plot_return_map.m) — visualize stability
- [`bSLIP_run.slx`](./01-bslip/bSLIP_run.slx) — Simulink model
- [`HM Simulations HW1 Report.pdf`](./01-bslip/HM%20Simulations%20HW1%20Report.pdf)

### [02 — Muscle-Driven Walker](./02-muscle-walker)

Tuned a muscle-driven walking model via **CMA-ES** (Covariance Matrix
Adaptation Evolution Strategy) optimization across multiple gait scenarios
(crouch gait, high-step gait). This was the foundation that fed into the
OpenSim final project.

The MATLAB scripts are organized by task:
- **Task 1** — base model setup and tuning
- **Task 2** — second variant with different controller parameterization
- **Task 3** — gait variant studies (crouch, high-step)

**Stack:** MATLAB · Simulink · CMA-ES · muscle dynamics
**Files:**
- [`main_muscleLegs.m`](./02-muscle-walker/main_muscleLegs.m) — top-level driver
- `main_task1_*.m`, `main_task2_*.m`, `main_task3_*.m` — per-task scripts
- `setup_muscleLegs_*.m` — model and controller initialization
- [`muscleLegs_task1.slx`](./02-muscle-walker/muscleLegs_task1.slx), [`muscleLegs_task2.slx`](./02-muscle-walker/muscleLegs_task2.slx) — Simulink models
- [`hw2_20251121.pdf`](./02-muscle-walker/hw2_20251121.pdf) — assignment description
- `cmaes_task*_set*.mat` — CMA-ES optimization results
