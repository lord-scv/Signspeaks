import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split

# Vocabulary definition
ALPHABETS = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
WORDS = ["HELLO", "THANKS", "YES", "NO", "PLEASE", "SORRY", "HELP", "GOOD", "BAD"]
VOCABULARY = ALPHABETS + WORDS

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

def load_dataset():
    X = []
    y = []
    
    # Create class-to-index map
    label_map = {label: num for num, label in enumerate(VOCABULARY)}
    
    print("Loading landmark sequences from disk...")
    for label in VOCABULARY:
        class_dir = os.path.join(DATA_DIR, label)
        if not os.path.exists(class_dir):
            print(f"Warning: Directory for class '{label}' does not exist. Skipping.")
            continue
            
        files = [f for f in os.listdir(class_dir) if f.endswith('.npy')]
        if len(files) == 0:
            print(f"Warning: No sequence files found for class '{label}'. Skipping.")
            continue
            
        for file in files:
            res = np.load(os.path.join(class_dir, file))
            # Shape check: expect (30, 63)
            if res.shape == (30, 63):
                X.append(res)
                y.append(label_map[label])
                
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    print(f"Dataset loaded. Total sequences: {X.shape[0]}, shape: {X.shape}")
    return X, y, label_map

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Load dataset
    X, y, label_map = load_dataset()
    
    if len(X) == 0:
        print("Error: No valid training data found. Please run simulate_data.py or collect_data.py first.")
        return
        
    # Convert labels to one-hot encoding
    num_classes = len(VOCABULARY)
    y_onehot = tf.keras.utils.to_categorical(y, num_classes=num_classes)
    
    # Split dataset into training and testing (80/20 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_onehot, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    
    # Build LSTM Model as per Section 9 of the PRD
    model = Sequential([
        Input(shape=(30, 63)),
        LSTM(64, return_sequences=True),
        LSTM(128, return_sequences=True),
        LSTM(64, return_sequences=False),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Save the label map for the server deployment
    classes_file = os.path.join(MODELS_DIR, "classes.json")
    with open(classes_file, 'w') as f:
        json.dump(VOCABULARY, f)
    print(f"Saved class names mapping to {classes_file}")
    
    # Callbacks
    model_path = os.path.join(MODELS_DIR, "signspeaks_model.keras")
    checkpoint = ModelCheckpoint(
        model_path, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1
    )
    early_stopping = EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True, mode='min', verbose=1
    )
    
    # Train
    print("Training model...")
    epochs = 40
    batch_size = 64
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        callbacks=[checkpoint, early_stopping],
        verbose=1
    )
    
    print(f"Training completed! Best model saved to {model_path}")

if __name__ == "__main__":
    main()
