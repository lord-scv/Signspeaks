import os
import time
import cv2
import numpy as np
import mediapipe as mp

# Vocabulary defined in the PRD
ALPHABETS = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
WORDS = ["HELLO", "THANKS", "YES", "NO", "PLEASE", "SORRY", "HELP", "GOOD", "BAD"]
VOCABULARY = ALPHABETS + WORDS

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
SEQUENCE_LENGTH = 30

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,  # P0 single hand only in v1
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def get_next_sequence_num(class_dir):
    """Finds the next available sequence index in the folder."""
    os.makedirs(class_dir, exist_ok=True)
    existing_files = [f for f in os.listdir(class_dir) if f.endswith('.npy')]
    indices = []
    for file in existing_files:
        try:
            indices.append(int(file.split('.')[0]))
        except ValueError:
            pass
    return max(indices) + 1 if indices else 0

def extract_landmarks(results):
    """Extracts 21 3D landmarks, normalizes them relative to the wrist, and flattens."""
    if not results.multi_hand_landmarks:
        return None
        
    hand_landmarks = results.multi_hand_landmarks[0] # Single hand
    coords = []
    for lm in hand_landmarks.landmark:
        coords.append([lm.x, lm.y, lm.z])
        
    coords = np.array(coords)
    
    # Wrist normalization: subtract landmark 0 (wrist) from all landmarks
    wrist = coords[0].copy()
    normalized_coords = coords - wrist
    
    return normalized_coords.flatten() # shape: (63,)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    current_class_idx = 0
    recording = False
    sequence_buffer = []
    
    print("\n" + "="*50)
    # Print instruction set
    print("SignSpeaks Data Collector")
    print("="*50)
    print("Controls:")
    print("  [SPACE] - Record a single sequence (30 frames)")
    print("  [n]     - Next class")
    print("  [p]     - Previous class")
    print("  [q]     - Quit")
    print("="*50 + "\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Flip the frame horizontally for mirror view
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        # Draw hand landmarks
        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
                
        # Current active class details
        label = VOCABULARY[current_class_idx]
        class_dir = os.path.join(DATA_DIR, label)
        next_seq_num = get_next_sequence_num(class_dir)
        
        # Draw HUD info
        cv2.putText(frame, f"CLASS: {label} ({current_class_idx+1}/{len(VOCABULARY)})", (10, 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Saved Sequences: {next_seq_num}", (10, 65), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
        
        if recording:
            # Active recording state
            landmarks = extract_landmarks(results)
            if landmarks is not None:
                sequence_buffer.append(landmarks)
                cv2.putText(frame, f"RECORDING FRAME: {len(sequence_buffer)}/{SEQUENCE_LENGTH}", (10, h - 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(frame, "HAND NOT DETECTED! Pause recording...", (10, h - 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
                
            # If sequence buffer is full, save it
            if len(sequence_buffer) == SEQUENCE_LENGTH:
                recording = False
                np_seq = np.array(sequence_buffer, dtype=np.float32)
                file_path = os.path.join(class_dir, f"{next_seq_num}.npy")
                np.save(file_path, np_seq)
                print(f"Saved: {file_path}")
                sequence_buffer = []
        else:
            # Idle state
            cv2.putText(frame, "Press [SPACE] to start recording", (10, h - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
            
        cv2.imshow("SignSpeaks Data Collector", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            if not recording:
                recording = True
                sequence_buffer = []
                print(f"Starting recording sequence for '{label}'...")
        elif key == ord('n'):
            current_class_idx = (current_class_idx + 1) % len(VOCABULARY)
            recording = False
            sequence_buffer = []
        elif key == ord('p'):
            current_class_idx = (current_class_idx - 1) % len(VOCABULARY)
            recording = False
            sequence_buffer = []

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()
