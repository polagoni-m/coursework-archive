/*
 * Project 1: Video-special effects
 * Author:  Mayank Goud Polagoni
 * File:    imgDisplay.cpp
 */


#include <opencv2/opencv.hpp>
#include <iostream>

int main() {
    // 1. Define the path to your image
    // Make sure to double up backslashes (\\) or use forward slashes (/)
    std::string image_path = "C:\\Users\\mayan\\Desktop\\IMG_6664.jpg";

    // 2. Read the image
    cv::Mat img = cv::imread(image_path);

    // 3. Check if the image was loaded successfully
    if (img.empty()) {
        std::cout << "Could not read the image: " << image_path << std::endl;
        return 1;
    }

    // 4. Create a window
    cv::namedWindow("My Image", cv::WINDOW_NORMAL);
    cv::resizeWindow("My Image", 800, 800);

    // 5. Display the image
    cv::imshow("My Image", img);

    // 6. Enter a loop checking for keypresses
    while (true) {
        // waitKey(0) waits indefinitely for a key press
        // returns the ASCII code of the key pressed
        char key = cv::waitKey(0);

        // 'q', quit the loop
        if (key == 'q') {
            std::cout << "Q pressed. Exiting..." << std::endl;
            break;
        }

        
        if (key == 's') {
            std::cout << "You pressed 's'!" << std::endl;
        }
    }

    cv::destroyAllWindows();
    return 0;
}