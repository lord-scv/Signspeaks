import os
import json
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from sentence_builder import SentenceBuilder

# Initialize FastAPI
app = FastAPI(title="SignSpeaks Real-Time ISL Backend")

# CORS middleware for React app communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins in development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
model_path = os.path.join(MODELS_DIR, "signspeaks_model.keras")
classes_path = os.path.join(MODELS_DIR, "classes.json")

# Global reference for model and vocabulary
model = None
vocabulary = []

# Global sentence builder instance for REST API manipulations (can also be updated via WS)
global_sentence_builder = SentenceBuilder()

@app.on_event("startup")
def startup_event():
    global model, vocabulary
    # Load vocabulary mapping
    if os.path.exists(classes_path):
        with open(classes_path, "r") as f:
            vocabulary = json.load(f)
        print(f"Loaded vocabulary: {len(vocabulary)} classes.")
    else:
        print("Warning: classes.json not found! Run training first.")
        vocabulary = [chr(i) for i in range(ord('A'), ord('Z') + 1)]  # Default fallback
        
    # Load trained model
    if os.path.exists(model_path):
        print(f"Loading trained LSTM model from {model_path}...")
        model = tf.keras.models.load_model(model_path)
        print("Model loaded successfully.")
    else:
        print(f"Warning: Model not found at {model_path}! Inference will return dummy results.")

class SentenceResponse(BaseModel):
    sentence: str

@app.get("/api/status")
def get_status():
    return {
        "status": "online",
        "model_loaded": model is not None,
        "vocabulary_size": len(vocabulary),
    }

@app.post("/api/reset", response_model=SentenceResponse)
def reset_sentence():
    sentence = global_sentence_builder.reset()
    return {"sentence": sentence}

@app.post("/api/delete", response_model=SentenceResponse)
def delete_last_word():
    sentence = global_sentence_builder.delete_last_word()
    return {"sentence": sentence}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("New WebSocket connection established.")
    
    # Connection-specific buffer and state
    rolling_buffer = []
    connection_sentence_builder = SentenceBuilder()
    
    try:
        while True:
            # Receive data as JSON
            data = await websocket.receive_text()
            payload = json.loads(data)
            
            # Expect payload: { "landmarks": [x0, y0, z0, ...] }
            landmarks = payload.get("landmarks", [])
            
            if len(landmarks) == 0:
                # Hand not detected; clear rolling buffer to prevent sequence stitch errors
                rolling_buffer.clear()
                # Send update back
                await websocket.send_json({
                    "label": "No Hand",
                    "confidence": 0.0,
                    "sentence": connection_sentence_builder.get_sentence()
                })
                continue
                
            # Check for correct coordinate list size (21 landmarks * 3 coordinates)
            if len(landmarks) != 63:
                await websocket.send_json({
                    "error": f"Invalid landmark dimensions. Expected 63, got {len(landmarks)}."
                })
                continue
                
            # Add frame to buffer
            rolling_buffer.append(landmarks)
            
            # Keep only the last 30 frames
            if len(rolling_buffer) > 30:
                rolling_buffer.pop(0)
                
            if len(rolling_buffer) < 30:
                # Buffer is still filling
                await websocket.send_json({
                    "label": "Buffering...",
                    "confidence": float(len(rolling_buffer)) / 30.0,
                    "sentence": connection_sentence_builder.get_sentence()
                })
                continue
                
            # Perform prediction once we have 30 frames
            if model is not None:
                # 1. Convert to numpy array of shape (30, 21, 3) for wrist normalization
                seq = np.array(rolling_buffer, dtype=np.float32).reshape(30, 21, 3)
                
                # 2. Wrist normalize (subtract wrist index 0 coordinates from all keypoints)
                for f in range(30):
                    wrist = seq[f, 0].copy()
                    seq[f] = seq[f] - wrist
                    
                # 3. Flatten back to (1, 30, 63)
                input_tensor = seq.reshape(1, 30, 63)
                
                # 4. Predict
                predictions = model(input_tensor, training=False)
                pred_probs = predictions.numpy()[0]
                class_idx = np.argmax(pred_probs)
                confidence = float(pred_probs[class_idx])
                predicted_label = vocabulary[class_idx]
                
                # 5. Update connection sentence builder
                current_sentence = connection_sentence_builder.add_prediction(predicted_label, confidence)
                
                # Keep global instance synced for API resets
                global_sentence_builder.words = connection_sentence_builder.words.copy()
                global_sentence_builder.current_sentence = current_sentence
                
                # Send result
                await websocket.send_json({
                    "label": predicted_label,
                    "confidence": confidence,
                    "sentence": current_sentence
                })
            else:
                # Fallback dummy logic if model is not loaded (useful for testing)
                await websocket.send_json({
                    "label": "MODEL_NOT_LOADED",
                    "confidence": 0.0,
                    "sentence": "Setup Error"
                })
                
    except WebSocketDisconnect:
        print("WebSocket connection closed.")
    except Exception as e:
        print(f"Error on WebSocket: {e}")
        try:
            await websocket.send_json({"error": str(e)})
        except:
            pass

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
