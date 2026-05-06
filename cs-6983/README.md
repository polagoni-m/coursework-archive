# CS 6983 — Human-Robot Interaction

> 1 homework assignment, Fall 2025, Northeastern University.

The course final project (Cozmo Rock-Paper-Scissors with personality
conditions, N=24 user study) is a separate repo:
[**cozmo-hri-rps**](https://github.com/polagoni-m/cozmo-hri-rps).

---

## Projects

### [01 — Implementing Gaze Behavior](./01-gaze-behavior)

Implemented gaze behavior on a simulated robot with a 10Hz control loop.
Designed the interaction logic for natural head movements and attention
shifts during simulated conversation. Uses TTS for the speech component.

The point of the assignment is to get a feel for the *small details*
that make robot interactions feel natural — gaze in particular is one of
the most heavily-studied HRI signals because it's how humans constantly
broadcast attention and engagement to each other.

**Stack:** Python · simulated robot · TTS
**Files:**
- [`robot.py`](./01-gaze-behavior/robot.py) — main behavior implementation
- [`draw_util.py`](./01-gaze-behavior/draw_util.py) — visualization helpers
- [`Homework 1.pdf`](./01-gaze-behavior/Homework%201.pdf) — assignment description
- [`requirement.txt`](./01-gaze-behavior/requirement.txt) — Python deps
