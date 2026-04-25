
import cv2
import numpy as np
import pandas as pd

import mediapipe as mp
import pyautogui
import time


def count_fingers(lst, hand_label):
    count = 0
    
    #calculating these values in range of 0-100 (these are basically distance between keypoints we are ysing)
    thresh_val = (lst.landmark[0].y*100 - lst.landmark[9].y*100)/2
    
    #calculating distance between all the fingers one by one
    if(lst.landmark[5].y*100 - lst.landmark[8].y*100) > thresh_val:
        count += 1
    
    if(lst.landmark[9].y*100 - lst.landmark[12].y*100) > thresh_val:
        count += 1
    
    if(lst.landmark[13].y*100 - lst.landmark[16].y*100) > thresh_val:
        count += 1
    
    if(lst.landmark[17].y*100 - lst.landmark[20].y*100) > thresh_val:
        count += 1
    
    
    #this calculation is only and only for thumb
    if hand_label == "Right":
        if(lst.landmark[4].x < lst.landmark[3].x):
            count += 1
    else:
        if (lst.landmark[4].x > lst.landmark[3].x):
            count += 1
    return count


cap = cv2.VideoCapture(0)
drawing = mp.solutions.drawing_utils
hands = mp.solutions.hands
hand_obj = hands.Hands(max_num_hands = 1)
last_action_time = 0
cooldown = 1.5
prev_y = 0
prev_x = 0

while True:
    ret , frame = cap.read()
    gray = cv2.cvtColor(frame , cv2.COLOR_BGR2GRAY)

    res = hand_obj.process(cv2.cvtColor(frame , cv2.COLOR_BGR2RGB))
    res_gray = cv2.cvtColor(frame , cv2.COLOR_BGR2RGB)
    
    
    if res.multi_hand_landmarks:
        hand_keyPoints = res.multi_hand_landmarks[0]
        hand_label = res.multi_handedness[0].classification[0].label
        
        fingers = count_fingers(hand_keyPoints, hand_label)
        print(fingers)
        
    
        if time.time() - last_action_time > cooldown:
            if fingers == 0:
                pyautogui.press('playpause')  # Pause
            elif fingers == 5:
                pyautogui.press('playpause')  # Play
                
            last_action_time = time.time()
            # elif fingers == 2:
            #     pyautogui.hotkey('ctrl', 'right')  # Next track
                
            # elif fingers == 3:
            #     pyautogui.hotkey('ctrl', 'left')  # Previous track
            
            x = hand_keyPoints.landmark[8].x  # use index finger (more stable)

            if fingers == 4:
                if prev_x != 0:
                    delta_x = x - prev_x

                    # Swipe Right → Next
                    if delta_x > 0.05:
                        pyautogui.press('nexttrack')
                        time.sleep(0.5)  # small delay to prevent spam

                    # Swipe Left → Previous
                    elif delta_x < -0.05:
                        pyautogui.press('prevtrack')
                        time.sleep(0.5)

                prev_x = x 
            else:
                prev_x = 0
            # Volume control using hand height
            y = hand_keyPoints.landmark[8].y

            # Only activate when 1 finger (index) is up
            if fingers == 1:
                if prev_y != 0:
                    if y < prev_y - 0.02:
                        pyautogui.press('volumeup')
                    elif y > prev_y + 0.02:
                        pyautogui.press('volumedown')

                prev_y = y
            else:
                prev_y = 0
    
            last_action_time = time.time()
            
        drawing.draw_landmarks(frame ,hand_keyPoints, hands.HAND_CONNECTIONS)
    
    if not ret:
        print("not found")
        break
    
    cv2.imshow("video cam " , frame)
    if cv2.waitKey(1) & 0xff == ord('q'):
        print("quit")
        break
    
cap.release()
cv2.destroyAllWindows()
