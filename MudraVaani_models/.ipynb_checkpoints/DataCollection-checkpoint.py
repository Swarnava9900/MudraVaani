import os
import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt

mp_holistic = mp.solutions.holistic # holistic model
mp_drawing = mp.solutions.drawing_utils # Drawing utilities

# keypoints detection model
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Color Conversion Blue Green Red to Red Green Blue
    image.flags.writeable = False                  # Image is no longer writeable
    results = model.process(image)                 # Make Prediction
    image.flags.writeable = True                   # Image is non writeable
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # Color Conversion vice versa
    return image, results

# keypoints plotting model
def draw_styled_landmarks(image, results):
    if results.face_landmarks:
        mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
                                 mp_drawing.DrawingSpec(color=(80, 110, 10), thickness=1, circle_radius=1),
                                 mp_drawing.DrawingSpec(color=(80, 256, 121), thickness=1, circle_radius=1))
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                                 mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=4),
                                 mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2))
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                 mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
                                 mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2))
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                 mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
                                 mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2))

# All Keypoints Extraction Model
def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33 * 4)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468 * 3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21 * 3)
    
    return np.concatenate([pose, face, lh, rh])

DATA_PATH = os.path.join('Mediapipe_Keypoints_Data')
actions = np.array(['hello', 'thanks', 'iloveyou', 'goodbye', 'please', 'sorry'])
videos = 30
frames_per_video = 30

# Attempting to Create Data Directory skips if already present
for action in actions:
    try: os.makedirs(os.path.join(DATA_PATH, action))
    except: pass

# Starting Video Capture
cap = cv2.VideoCapture(0)
quitFlag = False
with mp_holistic.Holistic(min_detection_confidence = 0.5, min_tracking_confidence = 0.5) as holistic:
    for action in actions:
        if quitFlag: break
        
        for video in range(videos):
            if quitFlag: break
            while True:
                ret, captured_frame = cap.read()
                image, results = mediapipe_detection(captured_frame, holistic)
                draw_styled_landmarks(image, results)
                cv2.putText(image, 'Press Spacebar to start:', (120, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.putText(image, f'Action: {action} | Video: {video}', (15, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.imshow('OpenCV Feed', image)
                key = cv2.waitKey(10)
                if key & 0xFF == ord(' '): break
                elif key & 0xFF == ord('q'):
                    quitFlag = True
                    break
                        
            if not quitFlag:
                frame_video = []
                for frame in range(frames_per_video):
                    ret, captured_frame = cap.read()
                    image, results = mediapipe_detection(captured_frame, holistic)
                    draw_styled_landmarks(image, results)
                    
                    cv2.putText(image, f'Action: {action} | Video: {video} | Frames: {frame}', (15, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    cv2.imshow('OpenCV Feed', image)
                        
                    keypoints = extract_keypoints(results)
                    frame_video.append(keypoints)
                    if cv2.waitKey(10) & 0xFF == ord('q'):
                        quitFlag = True
                        break
                        
                if not quitFlag:
                    try:
                        npy_path = os.path.join(DATA_PATH, action, f'vid_{str(video)}')
                        np.save(npy_path, frame_video)
                        print(f'File Saved: {npy_path}')
                    except: print(f'File Not Saved: {npy_path}')
            
cap.release()
cv2.destroyAllWindows()