Project 5: Recognition using Deep Networks
CS 5330: Pattern Recognition and Computer Vision

-----------------------------------------------------------------------
1. AUTHOR INFORMATION

Name: Mayank Goud Polagoni
NUID: 002475289
Email: Polagoni.m@northeastern.edu

-----------------------------------------------------------------------
2. LINKS

Custom Handwritten Digits: my_digits/ https://drive.google.com/drive/folders/1dlVENBWfOZf0wTe8qMeIcUppTWuS0nlP?usp=sharing
Custom Greek Letters: my_greek/ https://drive.google.com/drive/folders/1s1h2WUJmiRL0NY66cSYOt5OpCx8ps117?usp=sharing
All Plots: https://drive.google.com/drive/folders/1XLcGyrTM7ZobtyeQyGLuCzq--Eg1hRyM?usp=sharing

-----------------------------------------------------------------------
3. DEVELOPMENT ENVIRONMENT

Operating System: Windows
IDE/Editor: Windows PowerShell
Language: Python 3.13

Libraries/Tools:
- PyTorch (torch 2.11.0, CUDA 12.4)
- torchvision (0.26.0)
- matplotlib
- OpenCV (opencv-python)
- NumPy
- Pillow (PIL)

-----------------------------------------------------------------------
4. TIME TRAVEL DAYS

Time Travel Days Used: 1

-----------------------------------------------------------------------
5. PROJECT FILE STRUCTURE

mnist_train.py        - Task 1: Build, train, and save CNN on MNIST
mnist_eval.py         - Task 1E/F: Evaluate on test set and custom digits
mnist_analyze.py      - Task 2: Analyze filters and show filter effects
greek_transfer.py     - Task 3: Transfer learning on Greek letters
mnist_transformer.py  - Task 4: Vision Transformer implementation
experiment.py         - Task 5: Automated hyperparameter experiments
ext_gabor.py          - Extension 1: Gabor filter first layer
ext_pretrained.py     - Extension 2: Pre-trained ResNet18 filter analysis
ext_experiment.py     - Extension 3: Additional experiment dimensions

Generated Files:
- mnist_model.pth          (trained CNN model)
- greek_model.pth          (trained Greek letter model)
- mnist_transformer.pth    (trained transformer model)
- experiment_results.csv   (Task 5 experiment results)
- experiment_ext_results.csv (Extension 3 results)
- plot_*.png               (all generated plots)

Directories:
- data/                    (auto-downloaded MNIST/Fashion MNIST data)
- greek_train/             (27 Greek letter training images)
  - alpha/                 (9 alpha images)
  - beta/                  (9 beta images)
  - gamma/                 (9 gamma images)
- my_digits/               (custom handwritten digit images 0-9)
- my_greek/                (custom handwritten Greek letter images)

-----------------------------------------------------------------------
6. RUN INSTRUCTIONS

Install dependencies:
  pip install torch torchvision matplotlib opencv-python numpy pillow

For CUDA GPU support (recommended for Tasks 4-5):
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

TASK 1: Build and Train CNN (Parts A-D)
  python mnist_train.py

TASK 1E/F: Evaluate on Test Set and Custom Digits
  python mnist_eval.py
  python mnist_eval.py my_digits

TASK 2: Analyze Network Filters
  python mnist_analyze.py

TASK 3: Transfer Learning on Greek Letters
  Training:
    python greek_transfer.py
  Testing custom Greek letters:
    python greek_transfer.py my_greek

TASK 4: Vision Transformer
  python mnist_transformer.py

TASK 5: Hyperparameter Experiments
  python experiment.py

EXTENSIONS:
  python ext_gabor.py
  python ext_pretrained.py
  python ext_experiment.py

-----------------------------------------------------------------------
7. EXTENSIONS IMPLEMENTED

Extension 1: Gabor Filter First Layer (ext_gabor.py)
- Description: Replaces the first conv layer of the MNIST CNN with a
  hand-crafted bank of 10 Gabor filters (5 orientations x 2 frequencies).
  The Gabor layer is frozen and only the remaining layers are trained.
- Result: Achieved 98.46% test accuracy vs 98.22% for the original CNN.

Extension 2: Pre-trained Network Filter Analysis (ext_pretrained.py)
- Description: Loads a pre-trained ResNet18 (ImageNet) and visualizes
  the first 16 filters of conv1 (7x7) and layer1[0].conv1 (3x3).
  Compares the learned filters with our MNIST CNN's simpler filters.
- Result: ResNet18 learns oriented edge detectors, color blob detectors,
  and gradient filters similar to classical Gabor/Sobel filters.

Extension 3: Additional Experiment Dimensions (ext_experiment.py)
- Description: Extends Task 5 with two more dimensions on Fashion MNIST:
  Dimension 4: Dropout rate (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
  Dimension 5: Patch size/stride (4/4, 4/2, 7/7, 7/4, 7/2, 3/1)
- Result: Best dropout=0.2 (89.30%), best patch=4/2 (89.30%).
  The 3/1 config (676 tokens) exceeded GPU memory.

-----------------------------------------------------------------------
8. NOTES

- The CNN training (Task 1) runs on CPU and takes ~2-3 minutes.
- The Transformer (Task 4) and Experiments (Task 5) benefit greatly
  from a CUDA-enabled GPU. On CPU they may take 15-30 minutes each.
- mnist_eval.py imports MyNetwork from mnist_train.py, so both files
  must be in the same directory.
- greek_transfer.py saves the trained model to greek_model.pth on
  first run. Subsequent runs with a directory argument will load the
  saved model for testing without retraining.
- All plots are saved as PNG files in the working directory.
- The greek_train/ folder must contain alpha/, beta/, gamma/ subfolders
  with the provided 27 training images.
