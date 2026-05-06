Project 2: Content-Based Image Retrieval (CBIR)
CS 5330: Pattern Recognition and Computer Vision

-----------------------------------------------------------------------
1. AUTHOR INFORMATION

Name: Mayank Goud Polagoni
NUID: 002475289
Email: Polagoni.m@northeastern.edu

-----------------------------------------------------------------------
2. VIDEO SUBMISSION

Video Demo URL: https://drive.google.com/file/d/1sIQ5fYBeTk813rlw1aRApKFPXejlZyJM/view?usp=sharing

-----------------------------------------------------------------------
3. DEVELOPMENT ENVIRONMENT

Operating System: Windows
IDE: Visual Studio (C++)

Libraries/Tools:
- OpenCV (C++)
- C++17 filesystem

-----------------------------------------------------------------------
4. TIME TRAVEL DAYS

Time Travel Days Used: 1

-----------------------------------------------------------------------
5. REQUIRED INPUT FILES

IMPORTANT: The following files must be located in the same directory
as the executable (or the working directory of your IDE) for all
methods to work correctly:

1. ResNet18_olym.csv
   - Required for: resnet, custom, faces, gui
   - Usage: Provides 512-D ResNet18 embeddings for each image.
2. haarcascade_frontalface_alt2.xml
   - Required for: faces
   - Usage: OpenCV Haar Cascade model for face detection.
3. Note: The Olympus image database folder must be provided as the
   second command-line argument (directory path).

-----------------------------------------------------------------------
6. BUILD / RUN INSTRUCTIONS

1) Open the Visual Studio solution and build in Debug or Release mode.
2) Ensure the required input files listed above are copied into the
   same folder as the generated executable (e.g., x64/Release or x64/Debug).
3) Run from Visual Studio (Local Windows Debugger) OR run from a terminal.
   
Program Usage:
<exe_name> <target_image> <directory> <N> <method>

Methods Supported:
baseline, histogram, multi, texture, resnet, custom, faces, gui

-----------------------------------------------------------------------
7. COMMAND LINES FOR REQUIRED TASKS

NOTE: These examples assume the 'olympus' folder is in the same directory 
as the executable. Adjust the paths if your folder structure differs.

TASK 1 (baseline):
<exe_name> "olympus\pic.1016.jpg" "olympus" 4 baseline

TASK 2 (histogram):
<exe_name> "olympus\pic.0164.jpg" "olympus" 4 histogram

TASK 3 (multi-histogram):
<exe_name> "olympus\pic.0274.jpg" "olympus" 4 multi

TASK 4 (texture + color):
<exe_name> "olympus\pic.0535.jpg" "olympus" 4 texture

TASK 5 (resnet embeddings):
<exe_name> "olympus\pic.0893.jpg" "olympus" 4 resnet

TASK 7 (custom design: ResNet + color histogram):
<exe_name> "olympus\pic.0343.jpg" "olympus" 6 custom

-----------------------------------------------------------------------
8. EXTENSIONS TESTING INSTRUCTIONS

EXTENSION 1: Face-based Matching (faces)
- Requires: haarcascade_frontalface_alt2.xml in the working directory.
- Notes:
  * The target image must contain at least one detectable face.
  * Candidate images with zero detected faces are skipped.

Command:
<exe_name> "olympus\pic.0088.jpg" "olympus" 10 faces

EXTENSION 2: Interactive GUI Mode (gui)
- Description: Displays the target and top-N matches in an OpenCV window.
  A trackbar allows adjusting the weight of ResNet vs color histogram.
- Controls:
  * Use the trackbar "ResNet weight (%)" to change weights.
  * Press ESC or 'q' to quit.

Command:
<exe_name> "olympus\pic.0948.jpg" "olympus" 10 gui

-----------------------------------------------------------------------
9. NOTES

- For methods that use ResNet embeddings (resnet/custom/faces/gui),
  the target image filename must exist in ResNet18_olym.csv.
- If Visual Studio cannot find the CSV or Haar cascade file, verify your
  "working directory" or copy the files next to the executable.
- The program prints the ranked filenames in ascending order of distance,
  along with their corresponding distance values.
