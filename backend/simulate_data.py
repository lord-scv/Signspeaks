import os
import numpy as np

# Vocabulary defined in the PRD
ALPHABETS = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
WORDS = ["HELLO", "THANKS", "YES", "NO", "PLEASE", "SORRY", "HELP", "GOOD", "BAD"]
VOCABULARY = ALPHABETS + WORDS

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
SEQUENCES_PER_CLASS = 400
SEQUENCE_LENGTH = 30
NUM_FEATURES = 63  # 21 landmarks * 3 coordinates

def generate_mock_landmarks(class_idx, seq_idx):
    # Set seed based on class index and sequence index to ensure repeatability but variation
    np.random.seed(class_idx * 1000 + seq_idx)
    
    # 1. Generate a base hand pose (21, 3) for this class
    # We want different classes to have distinct base poses.
    class_seed = class_idx + 42
    state = np.random.RandomState(class_seed)
    base_pose = state.uniform(-0.2, 0.2, (21, 3))
    
    # Make sure wrist (index 0) is initially 0 for the base pose
    base_pose[0] = [0.0, 0.0, 0.0]
    
    # 2. Add sequence-specific variations (e.g., scale or slight rotations/translations)
    scale = np.random.uniform(0.9, 1.1)
    pose_variation = np.random.normal(0, 0.02, (21, 3))
    pose_variation[0] = [0.0, 0.0, 0.0]  # keep wrist variation 0
    
    modified_base = (base_pose + pose_variation) * scale
    
    # 3. Generate 30 frames of motion
    # We want a dynamic movement path, e.g., hand moving along a sine wave
    frames = []
    # Dynamic gesture velocity depending on class
    freq = (class_idx % 3 + 1) * 0.2
    
    for f in range(SEQUENCE_LENGTH):
        # Motion factor over time
        t = f / (SEQUENCE_LENGTH - 1)
        # Add smooth movement to all landmarks (simulating hand gesture speed/direction)
        motion_offset = np.sin(t * np.pi * freq) * np.array([0.05, 0.03, 0.02])
        
        # Every landmark moves together in the scene
        frame_pose = modified_base.copy()
        for i in range(1, 21):
            frame_pose[i] += motion_offset
            
        # Ensure wrist normalization: Subtract landmark 0 from all landmarks
        # This makes the wrist (landmark 0) exactly (0,0,0) and references everything relative to it.
        wrist = frame_pose[0].copy()
        frame_pose = frame_pose - wrist
        
        # Flatten (21, 3) to (63,)
        frames.append(frame_pose.flatten())
        
    return np.array(frames)  # shape: (30, 63)

def main():
    print("Generating simulated dataset...")
    os.makedirs(DATA_DIR, exist_ok=True)
    
    total_files = 0
    for class_idx, label in enumerate(VOCABULARY):
        class_dir = os.path.join(DATA_DIR, label)
        os.makedirs(class_dir, exist_ok=True)
        
        for seq_idx in range(SEQUENCES_PER_CLASS):
            sequence_data = generate_mock_landmarks(class_idx, seq_idx)
            
            file_path = os.path.join(class_dir, f"{seq_idx}.npy")
            np.save(file_path, sequence_data.astype(np.float32))
            total_files += 1
            
        if (class_idx + 1) % 5 == 0 or class_idx == len(VOCABULARY) - 1:
            print(f"Generated data for {class_idx + 1}/{len(VOCABULARY)} classes...")
            
    print(f"Successfully generated {total_files} simulation files in '{DATA_DIR}'!")

if __name__ == "__main__":
    main()
