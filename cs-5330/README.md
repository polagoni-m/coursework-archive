# CS 5330 — Pattern Recognition & Computer Vision

> 5 projects, Spring 2026, Northeastern University. Course taught from a
> classical-CV-first perspective: build the pipeline yourself before reaching
> for deep learning.

The course final project (a real-time multi-object tracker) is a separate repo:
[**multi-object-tracker**](https://github.com/polagoni-m/multi-object-tracker).

---

## Projects

### [01 — Video Special Effects](./01-video-effects)

Real-time C++ OpenCV filter pipeline applied to a live webcam feed. Custom
implementations of separable filters, color manipulation, and image processing
fundamentals.

**Stack:** C++ · OpenCV
**Report:** [`CS 5330 Project-1 Report.pdf`](./01-video-effects/CS%205330%20Project-1%20Report.pdf)

### [02 — Content-Based Image Retrieval](./02-cbir)

Image retrieval system comparing classical hand-crafted features (color
histograms, texture descriptors) against ResNet18 embeddings on a curated
image dataset. Demonstrates the practical tradeoffs between feature design
and learned representations.

**Stack:** C++ · OpenCV · ResNet18
**Report:** [`CS 5330 Project-2 Report.pdf`](./02-cbir/CS%205330%20Project-2%20Report.pdf)

### [03 — Real-Time 2D Object Recognition](./03-2d-recognition)

End-to-end recognition pipeline: thresholding → morphological cleaning →
region segmentation → feature extraction → custom classifier with persistent
training database. Live demo on a webcam feed.

**Stack:** C++ · OpenCV · custom classifier
**Report:** [`CS 5330 Project-3 Report.pdf`](./03-2d-recognition/CS%205330%20Project-3%20Report.pdf)

### [04 — Camera Calibration & Augmented Reality](./04-camera-ar)

Full intrinsic camera calibration via checkerboard, then real-time AR overlays
using `solvePnP`. Four extensions including animated 3D scenes and
keyboard-controlled virtual objects.

**Stack:** C++ · OpenCV · solvePnP
**Report:** [`CS 5330 Project-4 Report.pdf`](./04-camera-ar/CS%205330%20Project-4%20Report.pdf)

### [05 — Recognition using Deep Networks](./05-deep-networks)

CNN baseline on MNIST, then fine-tuning a Vision Transformer, transfer
learning to Greek letters, and extensions with Gabor filter feature extraction
and pretrained models. Saved model weights for MNIST CNN, MNIST Transformer,
and Greek-transfer model.

**Stack:** PyTorch · CNN · ViT · Gabor filters · transfer learning
**Report:** [`CS 5330 Project-5 Report.pdf`](./05-deep-networks/CS%205330%20Project-5%20Report.pdf)
