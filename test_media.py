import cv2
import mediapipe as mp
import numpy as np

# 1. Setup MediaPipe Hand Landmarker
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Create a hand landmarker instance
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,  # Track 2 hands now!
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)

# Download the model file first (see instructions below)
landmarker = HandLandmarker.create_from_options(options)

# Drawing specifications for hand landmarks
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (5, 9), (9, 13), (13, 17)  # Palm
]

# 2. Open the webcam
cap = cv2.VideoCapture(0)

# Finger tip IDs
tip_ids = [4, 8, 12, 16, 20]

print("Starting camera... Press 'q' to quit.")

frame_counter = 0

while True:
    success, img = cap.read()
    if not success:
        break
    
    # Flip the image
    img = cv2.flip(img, 1)
    
    # Convert to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Create MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    
    # Process the frame
    frame_counter += 1
    results = landmarker.detect_for_video(mp_image, frame_counter)
    
    # If hands are found
    if results.hand_landmarks:
        hand_number = 0
        total_all_fingers = 0  # Count fingers from both hands
        
        for hand_landmarks in results.hand_landmarks:
            hand_number += 1
            
            # Draw the hand skeleton manually
            h, w, c = img.shape
            
            # Draw landmarks (dots)
            for landmark in hand_landmarks:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                cv2.circle(img, (x, y), 5, (0, 255, 0), -1)
            
            # Draw connections (lines)
            for connection in HAND_CONNECTIONS:
                start_idx = connection[0]
                end_idx = connection[1]
                
                start_point = hand_landmarks[start_idx]
                end_point = hand_landmarks[end_idx]
                
                start_x = int(start_point.x * w)
                start_y = int(start_point.y * h)
                end_x = int(end_point.x * w)
                end_y = int(end_point.y * h)
                
                cv2.line(img, (start_x, start_y), (end_x, end_y), (255, 0, 0), 2)
            
            # List to keep track of which fingers are open
            fingers = []
            
            # --- Thumb Logic ---
            if hand_landmarks[tip_ids[0]].x < hand_landmarks[tip_ids[0] - 1].x:
                fingers.append(1)
            else:
                fingers.append(0)
            
            # --- Other 4 Fingers Logic ---
            for id in range(1, 5):
                if hand_landmarks[tip_ids[id]].y < hand_landmarks[tip_ids[id] - 2].y:
                    fingers.append(1)
                else:
                    fingers.append(0)
            
            # Count fingers for this hand
            total_fingers = fingers.count(1)
            total_all_fingers += total_fingers
            
            # Display count for each hand separately
            if hand_number == 1:
                cv2.putText(img, f"Hand 1: {total_fingers}", (10, 50), 
                           cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 3)
            else:
                cv2.putText(img, f"Hand 2: {total_fingers}", (10, 100), 
                           cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 3)
        
        # Display total from both hands
        cv2.rectangle(img, (20, 225), (170, 425), (0, 255, 0), cv2.FILLED)
        cv2.putText(img, str(total_all_fingers), (45, 375), cv2.FONT_HERSHEY_PLAIN,
                    10, (255, 0, 0), 25)
    
    # Show the image
    cv2.imshow("Finger Counter", img)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()