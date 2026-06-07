import React, { useEffect, useRef, useState } from 'react';
import { Camera as CameraIcon, CameraOff, Loader2 } from 'lucide-react';

const WebcamCapture = ({ onLandmarks, onStatusChange }) => {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const cameraInstanceRef = useRef(null);
  const handsInstanceRef = useRef(null);

  useEffect(() => {
    // Check if MediaPipe is loaded from CDN
    if (!window.Hands || !window.Camera || !window.drawConnectors) {
      setError("MediaPipe libraries failed to load from CDN. Please check your internet connection.");
      setLoading(false);
      return;
    }

    // Initialize MediaPipe Hands
    try {
      const hands = new window.Hands({
        locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
      });

      hands.setOptions({
        maxNumHands: 1,
        modelComplexity: 1,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });

      hands.onResults(onResults);
      handsInstanceRef.current = hands;
      setLoading(false);
    } catch (err) {
      console.error("Error initializing MediaPipe Hands:", err);
      setError("Failed to initialize gesture recognition model.");
      setLoading(false);
    }

    return () => {
      stopCamera();
      if (handsInstanceRef.current) {
        handsInstanceRef.current.close();
      }
    };
  }, []);

  const onResults = (results) => {
    if (!canvasRef.current || !videoRef.current) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const videoWidth = videoRef.current.videoWidth;
    const videoHeight = videoRef.current.videoHeight;

    // Set canvas dimensions if they don't match video
    if (canvas.width !== videoWidth) {
      canvas.width = videoWidth;
      canvas.height = videoHeight;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const handDetected = results.multiHandLandmarks && results.multiHandLandmarks.length > 0;
    onStatusChange({ handDetected });

    if (handDetected) {
      const landmarks = results.multiHandLandmarks[0];

      // Draw skeleton landmarks on canvas
      window.drawConnectors(ctx, landmarks, window.HAND_CONNECTIONS, {
        color: '#00F0FF',
        lineWidth: 3,
      });
      window.drawLandmarks(ctx, landmarks, {
        color: '#FF007A',
        lineWidth: 1,
        radius: 4,
      });

      // Flatten 21 landmarks into flat array of 63 coordinates
      const coords = [];
      landmarks.forEach((lm) => {
        coords.push(lm.x, lm.y, lm.z);
      });
      
      onLandmarks(coords);
    } else {
      // Send empty list to notify backend that no hand is in frame
      onLandmarks([]);
    }
  };

  const startCamera = async () => {
    if (cameraActive || !videoRef.current || !handsInstanceRef.current) return;
    setLoading(true);
    setError(null);

    try {
      const camera = new window.Camera(videoRef.current, {
        onFrame: async () => {
          if (videoRef.current) {
            await handsInstanceRef.current.send({ image: videoRef.current });
          }
        },
        width: 640,
        height: 480,
      });

      await camera.start();
      cameraInstanceRef.current = camera;
      setCameraActive(true);
      onStatusChange({ active: true });
    } catch (err) {
      console.error("Camera start failed:", err);
      setError("Webcam access denied or unavailable. Please enable permissions.");
      onStatusChange({ active: false });
    } finally {
      setLoading(false);
    }
  };

  const stopCamera = () => {
    if (cameraInstanceRef.current) {
      cameraInstanceRef.current.stop();
      cameraInstanceRef.current = null;
    }
    setCameraActive(false);
    onStatusChange({ active: false, handDetected: false });

    // Clear canvas
    if (canvasRef.current) {
      const canvas = canvasRef.current;
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
    // Reset points
    onLandmarks([]);
  };

  const toggleCamera = () => {
    if (cameraActive) {
      stopCamera();
    } else {
      startCamera();
    }
  };

  return (
    <div className="relative w-full max-w-2xl aspect-video rounded-2xl overflow-hidden border border-slate-700/50 bg-slate-900/60 shadow-xl group">
      {/* Video Element */}
      <video
        ref={videoRef}
        className="absolute top-0 left-0 w-full h-full object-cover scale-x-[-1]"
        playsInline
        muted
      />

      {/* Canvas Element for skeleton drawing */}
      <canvas
        ref={canvasRef}
        className="absolute top-0 left-0 w-full h-full object-cover scale-x-[-1] pointer-events-none z-10"
      />

      {/* Loading overlay */}
      {loading && (
        <div className="absolute inset-0 bg-slate-950/80 flex flex-col items-center justify-center z-20 transition-all duration-300">
          <Loader2 className="w-10 h-10 text-cyan-400 animate-spin mb-3" />
          <p className="text-slate-300 text-sm font-medium">Initializing camera & MediaPipe tracker...</p>
        </div>
      )}

      {/* Error overlay */}
      {error && (
        <div className="absolute inset-0 bg-slate-950/90 flex flex-col items-center justify-center p-6 text-center z-20">
          <CameraOff className="w-12 h-12 text-rose-500 mb-3" />
          <p className="text-rose-400 font-semibold mb-1">Webcam Connection Error</p>
          <p className="text-slate-400 text-sm max-w-md mb-4">{error}</p>
          <button
            onClick={toggleCamera}
            className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-white rounded-lg text-sm transition font-medium"
          >
            Retry Camera Access
          </button>
        </div>
      )}

      {/* Idle placeholder overlay */}
      {!cameraActive && !loading && !error && (
        <div className="absolute inset-0 bg-gradient-to-br from-slate-950/90 to-slate-900/90 flex flex-col items-center justify-center z-20">
          <div className="p-4 rounded-full bg-slate-800/50 border border-slate-700/50 mb-3 text-slate-400 group-hover:text-cyan-400 transition-all duration-300">
            <CameraIcon className="w-10 h-10" />
          </div>
          <p className="text-slate-200 font-semibold text-lg">Webcam is Inactive</p>
          <p className="text-slate-400 text-sm mb-5 max-w-xs text-center">Click the button below to start translating Indian Sign Language live</p>
          <button
            onClick={toggleCamera}
            className="px-6 py-2.5 bg-gradient-to-r from-cyan-500 to-indigo-600 hover:from-cyan-400 hover:to-indigo-500 text-white rounded-xl text-sm font-semibold shadow-lg shadow-cyan-500/20 transition-all duration-300"
          >
            Start Webcam Feed
          </button>
        </div>
      )}

      {/* Active control panel overlay */}
      {cameraActive && (
        <div className="absolute bottom-4 left-4 z-20">
          <button
            onClick={toggleCamera}
            className="px-4 py-2 bg-slate-900/80 backdrop-blur border border-slate-700/50 hover:bg-slate-800 text-slate-200 rounded-xl text-xs font-semibold flex items-center gap-2 transition"
          >
            <CameraOff className="w-4 h-4 text-rose-500" />
            Turn Off Camera
          </button>
        </div>
      )}
    </div>
  );
};

export default WebcamCapture;
