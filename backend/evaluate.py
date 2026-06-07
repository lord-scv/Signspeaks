import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Vocabulary definition
ALPHABETS = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
WORDS = ["HELLO", "THANKS", "YES", "NO", "PLEASE", "SORRY", "HELP", "GOOD", "BAD"]
VOCABULARY = ALPHABETS + WORDS

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

def load_dataset():
    X = []
    y = []
    
    label_map = {label: num for num, label in enumerate(VOCABULARY)}
    
    for label in VOCABULARY:
        class_dir = os.path.join(DATA_DIR, label)
        if not os.path.exists(class_dir):
            continue
            
        files = [f for f in os.listdir(class_dir) if f.endswith('.npy')]
        for file in files:
            res = np.load(os.path.join(class_dir, file))
            if res.shape == (30, 63):
                X.append(res)
                y.append(label_map[label])
                
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    return X, y, label_map

def main():
    # 1. Load dataset
    X, y, label_map = load_dataset()
    if len(X) == 0:
        print("Error: No data found.")
        return
        
    num_classes = len(VOCABULARY)
    y_onehot = tf.keras.utils.to_categorical(y, num_classes=num_classes)
    
    # 2. Split dataset (use same split parameters as train.py)
    _, X_test, _, y_test = train_test_split(
        X, y_onehot, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. Load model
    model_path = os.path.join(MODELS_DIR, "signspeaks_model.keras")
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
        
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    # 4. Predict
    print("Evaluating model...")
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    # 5. Classification Report
    print("\n" + "="*60)
    print("Classification Report:")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=VOCABULARY, zero_division=0))
    print("="*60 + "\n")
    
    # 6. Plot & Save Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(18, 14))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('SignSpeaks LSTM Gesture Classifier Confusion Matrix')
    plt.colorbar()
    
    tick_marks = np.arange(len(VOCABULARY))
    plt.xticks(tick_marks, VOCABULARY, rotation=45)
    plt.yticks(tick_marks, VOCABULARY)
    
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    cm_plot_path = os.path.join(MODELS_DIR, "confusion_matrix.png")
    plt.savefig(cm_plot_path)
    plt.close()
    
    print(f"Confusion matrix plot saved to: {cm_plot_path}")

if __name__ == "__main__":
    main()
