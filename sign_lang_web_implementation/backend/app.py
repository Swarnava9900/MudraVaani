import os
import cv2
import time
import numpy as np
import mediapipe as mp
from flask import Flask, render_template, Response
from flask_cors import CORS, cross_origin
from tensorflow.keras.models import load_model

last_word = None  # Global variable to store the last predicted word

app = Flask(__name__)
CORS(app, supports_credentials=True)  # Enable CORS for the Flask app

actions = np.array(['hello', 'thanks', 'i love you', 'goodbye', 'please', 'sorry'])

# Setting Up mediapipe for datapoints collection and plotting
mp_holistic = mp.solutions.holistic # holistic model
mp_drawing = mp.solutions.drawing_utils # Drawing utilities

# detect keypoints in the frames
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Color Conversion Blue Green Red to Red Green Blue
    image.flags.writeable = False                      # Image is no longer writeable
    results = model.process(image)                      # Make Prediction
    image.flags.writeable = True                       # Image is non writeable
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # Color Conversion vice versa
    
    return image, results

# draw the landmarks / keypoints on the frame
# def draw_styled_landmarks(image, results):
#     mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
#                              mp_drawing.DrawingSpec(color=(80,22,10), thickness=2, circle_radius=4), 
#                              mp_drawing.DrawingSpec(color=(80,44,121), thickness=2, circle_radius=2)
#                              ) 
#     mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
#                              mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4), 
#                              mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2)
#                              ) 
#     mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
#                              mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4), 
#                              mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
#                              ) 

# Extracting Keypoints Function
def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33 * 4)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468 * 3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21 * 3)
    
    return np.concatenate([pose, face, lh, rh])

# Flask app initialization
app = Flask(__name__)

model = load_model('model_RTSLD.h5')

# Optimized Flask routes and streaming
def generate_frames():
    sequence, sentence, predictions, threshold = [], [], [], 0.9
    cap = cv2.VideoCapture(0)
    global last_word
    
    # Check if a specific resolution is available and set it
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    with mp_holistic.Holistic(min_detection_confidence=0.7, min_tracking_confidence=0.7) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame for MediaPipe and model prediction
            image, results = mediapipe_detection(frame, holistic)
            # draw_styled_landmarks(image, results)
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-30:]

            if len(sequence) == 30:
                # Optimized model prediction
                res = model.predict(np.expand_dims(sequence, axis=0))[0]
                predictions.append(np.argmax(res))

                # Streamlined prediction logic
                if np.unique(predictions[-10:])[0] == np.argmax(res) and res[np.argmax(res)] > threshold:
                    current_prediction = actions[np.argmax(res)]
                    if not sentence or current_prediction != sentence[-1]:
                        sentence.append(current_prediction)
                        last_word = current_prediction  # Update the global variable with the last word
            
            # Encode and yield frame
            ret, buffer = cv2.imencode('.jpg', image)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            
def generate_predictions():
    global last_word
    while True:
        if last_word:
            yield f"data: {last_word}\n\n"
        time.sleep(1)

# Flask routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/predictions')
@cross_origin()
def predictions():
    return Response(generate_predictions(), mimetype='text/event-stream')

if __name__ == "__main__":
    app.run(debug=True)