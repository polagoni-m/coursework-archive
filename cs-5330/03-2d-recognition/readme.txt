Project 3: Real-time 2-D Object Recognition
CS 5330: Pattern Recognition and Computer Vision

-----------------------------------------------------------------------
1. AUTHOR INFORMATION

Name: Mayank Goud Polagoni
NUID: 002475289
Email: Polagoni.m@northeastern.edu

-----------------------------------------------------------------------
2. VIDEO SUBMISSION

Video Demo URL: https://drive.google.com/file/d/1bljc4Tl0C0DM7lvaXKwFiWJiUWQbTa6a/view?usp=sharing

-----------------------------------------------------------------------
3. DEVELOPMENT ENVIRONMENT

Operating System: Windows
IDE: Visual Studio (C++)

Libraries/Tools:
- OpenCV (C++)
- OpenCV DNN Module (for ResNet18 ONNX model)

-----------------------------------------------------------------------
4. TIME TRAVEL DAYS

Time Travel Days Used: 1 
-----------------------------------------------------------------------
5. REQUIRED INPUT FILES & DIRECTORIES

IMPORTANT: The following files and folders must be located in the same 
directory as the executable (or the working directory of your IDE):

1. resnet18-v2-7.onnx
   - Required for: Task 9 (Deep Learning CNN Embeddings)
   - Usage: Pre-trained ResNet18 network used for one-shot classification.
2. test_images/ (Folder)
   - Required for: Task 7, Task 9 (Batch Evaluation), and Extension 2.
   - Usage: Must contain the 15 .jpeg images used to generate the 
     confusion matrices.
3. CSV Databases (Auto-generated)
   - object_db.csv, cnn_db.csv, hu_db.csv will be created automatically 
     in the working directory when you train objects using the 'n' key.

-----------------------------------------------------------------------
6. BUILD / RUN INSTRUCTIONS

1) Open the Visual Studio solution and build in Debug or Release mode.
2) Ensure the required ONNX file and 'test_images' folder are copied 
   into the same folder as the generated executable.
3) Run the executable. 
   Note: The program defaults to VideoCapture(1) for an external USB 
   webcam. If you are using a built-in laptop camera, you may need to 
   change `VideoCapture cap(1);` to `VideoCapture cap(0);` in main.cpp.

This is an interactive real-time system. Once running, use the following 
keyboard controls to navigate the tasks:

PREPROCESSING TASKS:
  [0] Original Video
  [1] TASK 1: Threshold the input video
  [2] TASK 2: Clean up the binary image (Morphological Filter)
  [3] TASK 3: Segment the image into regions (Connected Comps)

BASELINE SYSTEM:
  [4] TASK 4 & 5: Compute Features (Fill/Ratio) & Train Mode
  [5] TASK 6: Live Classification (Scaled Euclidean Distance)
  [8] TASK 7: Batch Evaluation (Generates Confusion Matrix in console)

DEEP LEARNING SYSTEM:
  [6] TASK 9 (Part 1): CNN ResNet18 Embeddings & Train Mode
  [7] TASK 9 (Part 2): Live CNN One-Shot Classification
  [9] TASK 9 (Part 3): Batch Evaluation (CNN Confusion Matrix)

GLOBAL ACTIONS:
  [n] Train Object: Press 'n' in any Training Mode (4, 6, or h) to 
      freeze the frame and type a label in the console.
  [s] Save Screenshot of current view
  [q] Quit Program

-----------------------------------------------------------------------
7. EXTENSIONS TESTING INSTRUCTIONS

EXTENSION 1: Multi-Object Segmentation
- Instructions: Press '3' to enter Region Coloring mode. Place multiple 
  objects under the camera simultaneously. The system will color them 
  distinctly based on their relative size to prevent flickering.

EXTENSION 2: Detect Unknown Objects
- Instructions: Press '5' (Baseline) or '7' (CNN) to enter live 
  classification mode. Place an object under the camera that has NOT 
  been trained. The system will successfully flag and label it as 
  "Unknown" rather than making a false positive guess.

EXTENSION 3: Auto-Learn "Unknown" Objects
- Instructions: 
  1. Press '5' or '7' to enter live classification.
  2. Press 'a' to toggle AUTO-LEARN ON (indicated in the top right).
  3. Place an untrained object under the camera.
  4. The video feed will freeze, and a prompt will appear in the console 
     asking for a label. Type the name and hit Enter. 
  5. The system will instantly resume and classify the new object.

EXTENSION 4: Hu Moments (9-Feature Vector)
- Instructions: 
  1. Press 'h' to enter Hu Moments Training Mode. Press 'n' to train.
  2. Press 'j' to enter live classification using Hu Moments.
  3. Press 'k' to run the automated batch evaluation for Hu Moments.

EXTENSION 5: Expanded Object Database (10 Objects)
- Instructions: The system is capable of recognizing more than the base 
  5 objects. Press '4', '6', or 'h' and use the 'n' key to dynamically 
  train up to 10 (or more) objects into the database.