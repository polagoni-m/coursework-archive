Project 1: Video Special Effects
CS 5330: Pattern Recognition and Computer Vision

-----------------------------------------------------------------------
1. AUTHOR INFORMATION

Name: Mayank Goud Polagoni
NUID: 002475289
Email: Polagoni.m@northeatern.edu

-----------------------------------------------------------------------
2. VIDEO SUBMISSION

Video Demo URL: https://drive.google.com/file/d/1iXhyfhBLsKLyU8exhr_9miIv2uM5KKT0/view?usp=sharing

Note: The video demonstration was recorded directly using the in-app 
video recorder feature (Key 'v') implemented in the code.

-----------------------------------------------------------------------
3. TIME TRAVEL DAYS

Time Travel Days Used: 1

-----------------------------------------------------------------------
4. CODE & CONFIGURATION NOTES

* Operating System: Windows
* DA2Network.hpp Modification: 
  I had to make minor modifications to the provided 'DA2Network.hpp' 
  wrapper class to ensure compatibility with the Windows environment 
  and file paths.

-----------------------------------------------------------------------
5. REQUIRED INPUT FILES

IMPORTANT: The following files must be located in the same directory 
as the executable (or the working directory of your IDE) for the 
filters to work correctly:

1. model_fp16.onnx
   - Required for: Depth Heatmap [d], Bokeh [k], Virtual Background [2]
   - Source: Depth Anything V2 pre-trained model.

2. background.jpg
   - Required for: Virtual Background Task [2]
   - Usage: This image replaces the background pixels.

3. glasses.png
   - Required for: Interactive Smart Glasses Extension [o]
   - Note: Must be a PNG with a transparent alpha channel.

4. haarcascade_frontalface_alt2.xml
   - Required for: Face Detection [f], Smart Glasses [o]
   - Usage: Standard OpenCV Haar Cascade model for face detection.

-----------------------------------------------------------------------
6. KEYBOARD CONTROLS (USER GUIDE)

The application window must be in focus for keys to register.

-- Basic Tasks --
[n] : Normal Video (Task 2)
[g] : Greyscale - OpenCV Function (Task 3)
[h] : Greyscale - Custom Implementation (Task 4)
[p] : Sepia Tone Filter (Task 5)
[b] : 5x5 Gaussian Blur (Task 6) - Prints timing to console
[x] : Sobel X Filter (Task 7) - Vertical edges
[y] : Sobel Y Filter (Task 7) - Horizontal edges
[m] : Gradient Magnitude (Task 8)
[l] : Blur and Quantize (Task 9) - Cartoon effect
[f] : Toggle Face Detection (Task 10)

-- AI Depth Effects (Requires ONNX Runtime) --
[d] : Depth Heatmap (Task 11a)
[k] : Depth-Based Bokeh/Blur Effect (Task 11b)

-- Special Effects --
[1] : Negative Image (Task 12a)
[2] : Virtual Background (Task 12b) - Uses AI depth segmentation
[3] : Pencil Sketch (Task 12c)

-- Extensions --
[o] : Interactive Smart Glasses
      (Uses hand gesture recognition to toggle glasses overlay)

-- Utilities --
[s] : Save current frame as image (.jpg)
[v] : Start Video Recording (.mp4)
[0] : Stop Video Recording
[q] : Quit Application