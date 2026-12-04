import pickle
import cv2
import mediapipe as mp
import numpy as np

# --- 1. MODEL LOADING ---
# Load the pre-trained Random Forest model from the pickle file.
# This model has already "learned" the 45 classes.
model_dict = pickle.load(open('./models/model_protocol1.p', 'rb'))
model = model_dict['model']

# Initialize the webcam (Video Capture).
cap = cv2.VideoCapture(0)

# --- 2. MEDIAPIPE INITIALIZATION ---
# Setup the hand tracking utilities.
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Configuration:
# static_image_mode=False: Optimizes for VIDEO. It tracks hands from frame to frame
# instead of re-detecting them every time, making it much faster.
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)

# --- 3. CLASS LABEL MAPPING ---
# Maps the numeric output of the model (e.g., 0) to the human-readable Arabic letter (e.g., 'Alif').
labels_dict = {
    # Letters
    0: 'Alif', 1: 'Ba', 2: 'Ta', 3: 'Tha', 4: 'Jim', 5: 'Ha', 
    6: 'Kha', 7: 'Dal', 8: 'Dhal', 9: 'Ra', 10: 'Zay', 11: 'Sin', 
    12: 'Shin', 13: 'Sad', 14: 'Dad', 15: 'Tah', 16: 'Zah', 17: 'Ayn', 
    18: 'Ghayn', 19: 'Fa', 20: 'Qaf', 21: 'Kaf', 22: 'Lam', 23: 'Mim', 
    24: 'Nun', 25: 'Ha', 26: 'Waw', 27: 'Ya', 28: 'Alef Maqsura', 29: 'Hamza ala alif', 30: 'Hamza ta7ta alif', 
    31: 'Hamza ala Waw', 32: 'Hamza ala Ya', 33: 'Hamza ala satr',

    # Letters
    #0: 'ا', 1: 'ب', 2: 'ت', 3: 'ث', 4: 'ج', 5: 'ح', 
    #6: 'خ', 7: 'د', 8: 'ذ', 9: 'ر', 10: 'ز', 11: 'س', 
    #12: 'ش', 13: 'ص', 14: 'ض', 15: 'ط', 16: 'ظ', 17: 'ع', 
    #18: 'غ', 19: 'ف', 20: 'ق', 21: 'ك', 22: 'ل', 23: 'م', 
    #24: 'ن', 25: 'ه', 26: 'و', 27: 'ي', 28: 'ى', 29: 'أ', 30: 'إ', 
    #31: 'ؤ', 32: 'ئ', 33: 'ء',

    # Digits
    34: '0', 35: '1', 36: '2', 37: '3', 38: '4', 
    39: '5', 40: '6', 41: '7', 42: '8', 43: '9', 44: '10'
}

# --- 4. FEATURE EXTRACTION HELPERS (Same as Training) ---
# These functions MUST match the training script exactly. 
# If we change the math here, the model will receive "garbage" data.

def calculate_distance(p1, p2):
    """Calculate Euclidean distance for finger extension"""
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def calculate_angle(p1, p2, p3):
    """Calculate joint angles using vector dot product"""
    v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
    
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    return angle

def extract_advanced_features(hand_landmarks):
    """
    Real-time Feature Extraction:
    Converts the live hand skeleton into the 54-feature vector
    that the model expects.
    """
    features = []
    points = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
    
    # 1. Normalized Coordinates (42 features) - Handling scale invariance
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    min_x, min_y = min(x_coords), min(y_coords)
    max_x, max_y = max(x_coords), max(y_coords)
    
    for x, y in points:
        features.append((x - min_x) / (max_x - min_x + 1e-6))
        features.append((y - min_y) / (max_y - min_y + 1e-6))
    
    # 2. Geometry Features (12 features) - Distances and Angles
    wrist = points[0]
    fingertips = [4, 8, 12, 16, 20]
    for tip_idx in fingertips:
        dist = calculate_distance(wrist, points[tip_idx])
        features.append(dist)
    
    finger_joints = [(2, 3, 4), (6, 7, 8), (10, 11, 12), (14, 15, 16), (18, 19, 20)]
    for p1_idx, p2_idx, p3_idx in finger_joints:
        angle = calculate_angle(points[p1_idx], points[p2_idx], points[p3_idx])
        features.append(angle)
    
    palm_width = calculate_distance(points[5], points[17])
    features.append(palm_width)
    
    hand_width = max_x - min_x
    hand_height = max_y - min_y
    aspect_ratio = hand_width / (hand_height + 1e-6)
    features.append(aspect_ratio)
    
    return features

print("Advanced Sign Language Detection - Press 'q' to quit")

# --- 5. MAIN INFERENCE LOOP ---
while True:
    data_aux = []
    x_all = []
    y_all = []

    # Read frame from webcam
    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Detect Hands
    results = hands.process(frame_rgb)
    
    if results.multi_hand_landmarks:
        # Sort hands left-to-right to maintain consistency
        sorted_hands = sorted(results.multi_hand_landmarks, key=lambda hand: hand.landmark[0].x)
        
        for hand_landmarks in sorted_hands:
            # VISUALIZATION: Draw the skeleton on the video frame
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())

            # Collect raw coordinates for drawing the Bounding Box later
            for lm in hand_landmarks.landmark:
                x_all.append(lm.x)
                y_all.append(lm.y)
            
            # MATH: Convert live landmarks -> 54 Features
            hand_features = extract_advanced_features(hand_landmarks)
            data_aux.extend(hand_features)

        # LOGIC: Zero-Padding
        # If we only see 1 hand, fill the rest with zeros to reach 108 features.
        if len(data_aux) == 54:
            data_aux.extend([0.0] * 54)

        # --- 6. PREDICTION & DISPLAY ---
        if len(data_aux) == 108:
            # Run the Model!
            # predict returns the class ID (e.g., 0)
            prediction = model.predict([np.asarray(data_aux)])
            
            # predict_proba returns the confidence (e.g., 0.95 for 95%)
            probabilities = model.predict_proba([np.asarray(data_aux)])[0]
            confidence = max(probabilities) * 100

            # Convert ID to Text (e.g., 0 -> "Alif")
            predicted_character = labels_dict[int(prediction[0])]

            # Draw the Green Bounding Box around the hand(s)
            x1 = int(min(x_all) * W) - 10
            y1 = int(min(y_all) * H) - 10
            x2 = int(max(x_all) * W) + 10
            y2 = int(max(y_all) * H) + 10

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
            
            # Show the Text Label and Confidence Percentage
            text = f"{predicted_character} ({confidence:.1f}%)"
            cv2.putText(frame, text, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA)

    # Show the final video feed
    cv2.imshow('Advanced Arabic Sign Language Detection', frame)
    
    # Exit if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()