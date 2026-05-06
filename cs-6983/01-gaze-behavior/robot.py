import matplotlib.pyplot as plt
import threading 
import time
import cv2
import pyttsx3
from draw_util import *
import mediapipe as mp 
import numpy as np     
import math 
import random

class Robot():

    def __init__(self):
        self.joint_angles = {
            'pan': 0,
            'tilt': 0
        }

        self.objects_in_env = {
            'picture': (5, -1, 1),
            'bookshelf': (-5, -1, 1),
        }

        self.completed = False
        self.mutual_gaze_flag = False
        self.engine = pyttsx3.init()
        self.is_speaking = False
        self.speaking_phrase = None
        self.current_word = None
        self.engine.connect('finished-utterance', self._on_speech_end)
        self.engine.connect('started-word', self._on_word_start)
        self.engine.connect('started-utterance', self._on_speech_start)

        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(max_num_faces=1)

    def _on_speech_start(self, name):
        self.is_speaking = True
        print("Speech started")

    def _on_speech_end(self, name, completed):
        self.is_speaking = False
        self.current_word = None
        print("Speech ended")

        if self.speaking_phrase:
            for obj_name in self.objects_in_env.keys():
                if obj_name.lower() in self.speaking_phrase.lower():
                    print(f"--- Returning Gaze to User after looking at '{obj_name}' ---")
                    self.joint_angles['pan'] = 0
                    self.joint_angles['tilt'] = 0
                    break

    
    def _on_word_start(self, name, location, length):
        if self.speaking_phrase:
            self.current_word = self.speaking_phrase[location:location+length]
            print(f"Speaking: {self.current_word}")

            for obj_name, coords in self.objects_in_env.items():
                if obj_name.lower() in self.current_word.lower():
                    x, y, z = coords

                    pan_rad = math.atan2(x, y)
                    pan_deg = math.degrees(pan_rad)

                    dist_xy = math.sqrt(x**2 + y**2)
                    tilt_rad = math.atan2(-z, dist_xy)
                    tilt_deg = math.degrees(tilt_rad)

                    print(f"--- Deictic Gaze Triggered! Looking at Pan={pan_deg:.1f}, Tilt={tilt_deg:.1f} ---")
                    self.joint_angles['pan'] = pan_deg
                    self.joint_angles['tilt'] = tilt_deg
                    break

    def wait_until_done_speaking(self):
        time.sleep(0.05)
        while self.is_speaking:
            try:
                self.engine.iterate()
            except ValueError:
                time.sleep(0.05)
                continue
            time.sleep(0.01)

    def speak(self, text, blocking=False):
        self.engine.say(text)
        self.speaking_phrase = text
        if blocking:
            self.wait_until_done_speaking()

    def draw(self, ax):
        plot_robot(ax, pan=self.joint_angles['pan'], tilt=self.joint_angles['tilt'])

    def enable_mutual_gaze(self):
        self.mutual_gaze_flag = True
    
    def disable_mutual_gaze(self):
        self.mutual_gaze_flag = False


    def mutual_gaze_loop(self, webcam_image):
        if self.mutual_gaze_flag:
            h, w, _ = webcam_image.shape
            results = self.face_mesh.process(webcam_image)
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                nose_tip = face_landmarks.landmark[1]
                x = nose_tip.x * w
                y = nose_tip.y * h
                pan_error = x - (w / 2)
                tilt_error = y - (h / 2)
                self.joint_angles['pan'] = -0.1 * pan_error
                self.joint_angles['tilt'] = 0.1 * tilt_error
        else:
            pass
            #self.joint_angles['pan'] = 0 # degrees
            #self.joint_angles['tilt'] = 0 # degrees

    def perform_gaze_aversion(self):

        length = max(0.5, random.gauss(3.54, 1.26))
        start_offset = random.gauss(-1.32, 0.47) 
        end_offset = random.gauss(2.23, 0.63)

        print(f"--- Gaze Aversion scheduled: start_offset={start_offset:.2f}s, duration={length:.2f}s ---")

        if start_offset > 0:
            time.sleep(start_offset)
        
        pan_avert = self.joint_angles['pan'] + random.choice([-5, 5])
        tilt_avert = self.joint_angles['tilt'] + 20

        print(f"--- Performing Gaze Aversion: pan={pan_avert:.1f}, tilt={tilt_avert:.1f} ---")

        self.joint_angles['pan'] = pan_avert
        self.joint_angles['tilt'] = tilt_avert

        time.sleep(length)

        print("--- Returning from Gaze Aversion ---")
        self.joint_angles['pan'] = 0
        self.joint_angles['tilt'] = 0


    def interaction_logic_seperate_thread(self):

        self.enable_mutual_gaze()
        time.sleep(5)
        self.disable_mutual_gaze()

        self.joint_angles['pan'] = 0
        self.joint_angles['tilt'] = 0
        time.sleep(0.5)

        # self.joint_angles['pan'] = 30 # degrees
        self.speak("I am a robot.", blocking=True)
        self.speak("look at that picture.", blocking=True)
        print(self.objects_in_env['picture'])
        time.sleep(2)
        # self.joint_angles['pan'] = 0 # degrees
        self.perform_gaze_aversion()

        self.speak("I think it is very pretty.", blocking=True)
        self.speak("It reminds me of the fun times I had when I was a baby robot.", blocking=True)

        # this tells the main control loop to stop
        self.completed = True


    def start(self):
        cap = cv2.VideoCapture(0) # 0 for the default webcam
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        fig.canvas.mpl_connect('close_event', lambda event: setattr(self, 'completed', True))
        self.engine.startLoop(False)
        first_loop = True
        interaction_thread = None

        while cap.isOpened() and not self.completed:
            success, image = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                # If loading a video, use 'break' instead of 'continue'.
                continue
            
            # make it easier to process.
            image.flags.writeable = False
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            if first_loop:
                interaction_thread = threading.Thread(target=self.interaction_logic_seperate_thread)
                interaction_thread.start()
                first_loop = False

            # do the mutual gaze thing later to help with code
            self.mutual_gaze_loop(image)
            # iterate the TTS engine            
            self.engine.iterate()
            self.draw(ax)
            time.sleep(0.1)

        # clean up        
        if interaction_thread:
            interaction_thread.join()
        self.engine.endLoop()
        plt.close(fig)



if __name__ == "__main__":
    robot = Robot()
    robot.start()
