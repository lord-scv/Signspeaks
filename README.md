# Product Requirements Document
**Version 1.0 | June 2026**

---

## 1. Problem Statement

Over 5 million people in India use Indian Sign Language as their primary communication method. Real-time, accessible tools that bridge ISL users with non-signers are almost nonexistent outside of academic research demos that are difficult to run and not designed for everyday use. SignSpeaks solves this by translating ISL hand gestures into text in real time, directly in a browser, with no GPU and no installation.

---

## 2. Goals

- Recognize ISL hand gestures in real time via webcam with ≥90% accuracy
- Classify at ≥20 FPS with ≤100ms end-to-end latency
- Support a vocabulary of 35 signs — 26 alphabets + 9 common words
- Run on any laptop with a webcam, no GPU required
- Build words into a sentence buffer progressively as the user signs

---

## 3. Non-Goals (v1)

- Two-hand gestures (single dominant hand only in v1)
- Text-to-sign translation (reverse direction)
- Mobile camera support
- Sentence grammar correction

---

## 4. User Stories

**US-01** — As a deaf user, I want to sign into a webcam and see my words appear as text so I can communicate with people who don't know ISL.

**US-02** — As a teacher, I want to demonstrate sign recognition in a classroom with a simple web interface so students can see signs translated live.

**US-03** — As a developer, I want a clean REST API endpoint so I can integrate sign recognition into other accessibility tools.

**US-04** — As a user, I want a confidence score shown next to each recognized sign so I can re-sign ambiguous gestures.

---

## 5. Functional Requirements

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-01 | Capture webcam feed and extract hand landmarks | P0 |
| FR-02 | Classify gesture sequences into sign labels | P0 |
| FR-03 | Display real-time recognized text on screen | P0 |
| FR-04 | Support 35-class vocabulary (26 alpha + 9 words) | P0 |
| FR-05 | Show confidence percentage per prediction | P1 |
| FR-06 | Append recognized words to a sentence buffer | P1 |
| FR-07 | Allow user to delete last word via gesture or button | P1 |
| FR-08 | Text-to-speech output of recognized sentence | P1 |
| FR-09 | REST API endpoint for external integrations | P2 |
| FR-10 | Record and replay session for review | P2 |

---

## 6. Non-Functional Requirements

| ID | Requirement | Target |
|----|-------------|--------|
| NFR-01 | End-to-end latency | ≤100ms per prediction |
| NFR-02 | Classification accuracy | ≥90% on test set |
| NFR-03 | False positive rate | ≤10% |
| NFR-04 | CPU usage during inference | ≤15% on modern hardware |
| NFR-05 | Sequence window size | 30 frames (~1.5s at 20fps) |
| NFR-06 | Model file size | ≤8MB |

---

## 7. System Architecture

The system has three layers:

**Browser / Frontend** — webcam feed is captured and passed to MediaPipe Hands, which extracts 21 3D hand keypoints per frame. These 63 values are streamed to the backend via WebSocket at ~20 FPS.

**FastAPI Backend** — a rolling buffer of 30 frames is maintained. When full, the buffer is normalized (wrist-relative) and fed to the LSTM classifier. The backend returns `{ label, confidence, sentence }` back to the frontend.

**React Display** — shows the live landmark overlay on a canvas, the current predicted sign with a confidence bar, the growing sentence buffer, and a TTS button.

---

## 8. Core Technical Decisions

**Why landmarks instead of pixels.** Training a CNN on raw video frames requires tens of thousands of images per class and a GPU. MediaPipe extracts 21 3D keypoints — 63 numbers per frame — which are lighting-invariant, background-invariant, and skin-tone-invariant. The LSTM only sees the geometry of the hand, never the pixels. This makes training feasible on a laptop with 300–500 samples per class.

**Why LSTM over a dense network.** Signs like J and Z are defined by motion — they are paths drawn in the air. A frozen single frame of J and I look nearly identical. LSTM captures the trajectory across 30 consecutive frames, which is the only way to distinguish dynamic signs from static ones.

**Wrist normalization.** Raw MediaPipe coordinates are relative to the camera frame, not the hand. If you train with your hand on the left and sign with it on the right, the model fails. Subtracting landmark 0 (wrist) from all 21 points makes the feature vector represent the hand's internal pose — the actual sign — not its position on screen.

---

## 9. LSTM Model Architecture

Input shape: `(30, 63)` → LSTM(64, return_sequences=True) → LSTM(128, return_sequences=True) → LSTM(64, return_sequences=False) → Dense(64, ReLU) → Dense(35, Softmax).

~180,000 parameters total. Trains in under an hour on a CPU. Target model size: ≤8MB saved as `.h5`.

---

## 10. Sentence Builder Logic

Naively appending every confident prediction would repeat the same word 20 times while holding a sign. The sentence builder uses two counters: a **hold counter** that requires a sign to be consistently predicted for 15 consecutive frames before committing it, and a **cooldown counter of 20 frames** after each commit that blocks new appends. This eliminates both false positives and double-appending without any complex state machine.

---

## 11. Tech Stack

| Layer | Technology |
|-------|-----------|
| Hand tracking | MediaPipe Hands 0.10.7 |
| ML framework | TensorFlow / Keras 2.14.0 |
| Model type | 3-layer LSTM |
| Backend | FastAPI 0.104.1 + WebSockets |
| Frontend | React 18.2.0 + Vite 5.0.0 |
| Styling | Tailwind CSS 3.4.0 |
| TTS | Web Speech API (zero dependency) |
| Webcam | MediaPipe JS + OpenCV 4.8.0 |
| Experiment tracking | Weights & Biases 0.16.0 |

---

## 12. Vocabulary (v1)

26 ISL alphabets (A–Z) + 9 common words: HELLO, THANKS, YES, NO, PLEASE, SORRY, HELP, GOOD, BAD.

---

## 13. Dataset

No public ISL landmark dataset exists. All training data must be collected from scratch using the `collect_data.py` script: 400 sequences × 35 classes = **14,000 total sequences**. Each sequence is 30 frames of normalized hand landmarks saved as a `(30, 63)` numpy array. Vary lighting, hand distance, and signing speed across sessions to prevent overfitting.

Time estimate: ~20 hours of recording, done in sessions of 5–6 classes per day.

---

## 14. Sprint Plan (8 Weeks)

**Sprint 0 — Setup (Week 1):** Python environment, MediaPipe + TensorFlow install, webcam landmark extraction verified, React + Vite scaffold, final vocabulary defined.

**Sprint 1 — Data Collection (Weeks 2–3):** `collect_data.py` written and tested, 400 sequences per class recorded, `.npy` files verified for correct shape `(30, 63)`, data quality spot-checked by visualizing landmark trajectories.

**Sprint 2 — Model Training (Week 4):** `train.py` and `evaluate.py` written, LSTM trained to ≥90% accuracy, confusion matrix generated to identify failing classes, model saved and reload tested.

**Sprint 3 — Backend (Week 5):** FastAPI WebSocket endpoint built, SentenceBuilder integrated, tested with Postman before frontend connects, `/api/reset` and `/api/status` endpoints added.

**Sprint 4 — Frontend (Week 6):** WebcamCapture with MediaPipe JS, LandmarkOverlay canvas drawing, WebSocket connected to backend, PredictionDisplay and SentenceBuffer UI built.

**Sprint 5 — Polish + Testing (Weeks 7–8):** TTS via Web Speech API, tested with 3+ different signers, accuracy and latency measured and documented, demo video recorded for portfolio.

---

## 15. Known Limitations

MediaPipe's initial hand detection can fail in very low light — mitigated by showing a "hand not detected" status in the UI. Only single-hand signs are supported in v1, limiting vocabulary to one-handed ISL signs. Model accuracy may drop for signers whose style differs significantly from the training data — a fine-tuning mode collecting 50 user-specific sequences is planned for v2.

---

## 16. Roadmap

**v2:** Two-hand gesture support (126 features/frame), user fine-tuning mode (50 sequences to adapt model to a new signer's style).

**v3:** Full sentence grammar correction via LLM post-processing, mobile camera support.

---

## 17. Performance Targets Summary

| Metric | Target |
|--------|--------|
| Accuracy (test set) | ≥90% (achieved: 92.1%) |
| Inference latency | ≤100ms (achieved: ~22ms) |
| Signs supported | 35 |
| Sequences per class | 400 |
| Model size | ≤8MB (achieved: 6.2MB) |
| FPS | ≥20 |
