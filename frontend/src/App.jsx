import React, { useState, useEffect, useRef } from 'react';
import { 
  Activity, 
  Volume2, 
  Trash2, 
  CornerDownLeft, 
  BookOpen, 
  Wifi, 
  WifiOff, 
  Video,
  Sparkles,
  RefreshCw,
  Hand
} from 'lucide-react';
import WebcamCapture from './components/WebcamCapture';

// API Configuration
const BACKEND_URL = "http://localhost:8000";
const WS_URL = "ws://localhost:8000/ws";

// Complete Vocabulary (26 Alphabets + 9 Common Words)
const ALPHABETS = Array.from({ length: 26 }, (_, i) => String.fromCharCode(65 + i));
const WORDS = ["HELLO", "THANKS", "YES", "NO", "PLEASE", "SORRY", "HELP", "GOOD", "BAD"];
const VOCABULARY = [...ALPHABETS, ...WORDS];

function App() {
  // Connection states
  const [wsStatus, setWsStatus] = useState("disconnected"); // disconnected, connecting, connected
  const [serverStatus, setServerStatus] = useState("offline"); // online, offline
  const [cameraActive, setCameraActive] = useState(false);
  const [handDetected, setHandDetected] = useState(false);

  // Prediction states
  const [currentLabel, setCurrentLabel] = useState("...");
  const [confidence, setConfidence] = useState(0.0);
  const [sentence, setSentence] = useState("");

  // Performance telemetry
  const [latency, setLatency] = useState(0);
  const [fps, setFps] = useState(0);
  const [fpsCounter, setFpsCounter] = useState(0);
  const [isSpeaking, setIsSpeaking] = useState(false);

  // Web Socket Reference
  const wsRef = useRef(null);
  const latencyStartRef = useRef(null);
  const fpsIntervalRef = useRef(null);

  // Check backend server status
  const checkServerStatus = async () => {
    try {
      const response = await fetch(`${BACKEND_URL}/api/status`);
      if (response.ok) {
        setServerStatus("online");
      } else {
        setServerStatus("offline");
      }
    } catch {
      setServerStatus("offline");
    }
  };

  // Re-check server status periodically
  useEffect(() => {
    checkServerStatus();
    const interval = setInterval(checkServerStatus, 5000);
    return () => clearInterval(interval);
  }, []);

  // Establish WebSocket connection
  const connectWebSocket = () => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) return;

    setWsStatus("connecting");
    const ws = new WebSocket(WS_URL);

    ws.onopen = () => {
      console.log("WebSocket connected");
      setWsStatus("connected");
    };

    ws.onmessage = (event) => {
      try {
        const data = jsonParse(event.data);
        if (data.error) {
          console.error("Server WebSocket error:", data.error);
          return;
        }

        // Measure roundtrip latency
        if (latencyStartRef.current) {
          const delta = performance.now() - latencyStartRef.current;
          setLatency(Math.round(delta));
        }

        // Update predictions and sentence
        if (data.label) {
          setCurrentLabel(data.label);
          setConfidence(data.confidence || 0);
          setSentence(data.sentence || "");
          
          // Increment frame counter for FPS measurement
          if (data.label !== "Buffering..." && data.label !== "No Hand") {
            setFpsCounter((prev) => prev + 1);
          }
        }
      } catch (err) {
        console.error("Error parsing WebSocket message:", err);
      }
    };

    ws.onclose = () => {
      console.log("WebSocket disconnected");
      setWsStatus("disconnected");
      setCurrentLabel("...");
      setConfidence(0.0);
    };

    ws.onerror = (err) => {
      console.error("WebSocket error:", err);
      ws.close();
    };

    wsRef.current = ws;
  };

  const jsonParse = (str) => {
    try {
      return JSON.parse(str);
    } catch {
      return {};
    }
  };

  const disconnectWebSocket = () => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setWsStatus("disconnected");
  };

  // Connect WebSocket when camera becomes active, disconnect when inactive
  useEffect(() => {
    if (cameraActive) {
      connectWebSocket();
    } else {
      disconnectWebSocket();
    }
    return () => disconnectWebSocket();
  }, [cameraActive]);

  // Compute inference FPS
  useEffect(() => {
    if (cameraActive) {
      fpsIntervalRef.current = setInterval(() => {
        setFps(fpsCounter);
        setFpsCounter(0);
      }, 1000);
    } else {
      setFps(0);
      setFpsCounter(0);
    }
    return () => {
      if (fpsIntervalRef.current) {
        clearInterval(fpsIntervalRef.current);
      }
    };
  }, [cameraActive, fpsCounter]);

  // Callback to handle incoming landmarks from MediaPipe
  const handleLandmarks = (coords) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      latencyStartRef.current = performance.now();
      wsRef.current.send(JSON.stringify({ landmarks: coords }));
    }
  };

  const handleStatusChange = (status) => {
    if (status.active !== undefined) setCameraActive(status.active);
    if (status.handDetected !== undefined) setHandDetected(status.handDetected);
  };

  // REST API Actions
  const handleResetSentence = async () => {
    try {
      const response = await fetch(`${BACKEND_URL}/api/reset`, { method: 'POST' });
      const data = await response.json();
      setSentence(data.sentence);
    } catch (err) {
      console.error("Failed to reset sentence:", err);
    }
  };

  const handleDeleteLastWord = async () => {
    try {
      const response = await fetch(`${BACKEND_URL}/api/delete`, { method: 'POST' });
      const data = await response.json();
      setSentence(data.sentence);
    } catch (err) {
      console.error("Failed to delete word:", err);
    }
  };

  // TTS Output
  const handleSpeak = () => {
    if ('speechSynthesis' in window && sentence) {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(sentence);
      utterance.rate = 0.9;
      
      utterance.onstart = () => setIsSpeaking(true);
      utterance.onend = () => setIsSpeaking(false);
      utterance.onerror = () => setIsSpeaking(false);
      
      window.speechSynthesis.speak(utterance);
    }
  };

  return (
    <div className="min-h-screen bg-[#070a13] text-slate-100 flex flex-col font-sans select-none antialiased">
      {/* Background Glows */}
      <div className="absolute top-0 left-1/4 w-[500px] h-[500px] bg-cyan-500/5 rounded-full blur-[120px] pointer-events-none" />
      <div className="absolute bottom-0 right-1/4 w-[600px] h-[600px] bg-indigo-500/5 rounded-full blur-[150px] pointer-events-none" />

      {/* Navigation Header */}
      <header className="sticky top-0 z-40 w-full border-b border-slate-900 bg-[#070a13]/70 backdrop-blur-md px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-cyan-400 to-indigo-600 flex items-center justify-center shadow-lg shadow-cyan-400/20">
            <Sparkles className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="text-xl font-extrabold tracking-tight bg-gradient-to-r from-white via-slate-100 to-slate-400 bg-clip-text text-transparent font-display">
              SignSpeaks
            </h1>
            <p className="text-[10px] text-slate-400 font-medium tracking-wide uppercase">Real-Time ISL Translator</p>
          </div>
        </div>

        {/* Telemetry Status Bar */}
        <div className="flex items-center gap-4">
          {/* API Server status */}
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-900/50 border border-slate-800/80 text-xs">
            <span className={`w-2 h-2 rounded-full ${serverStatus === "online" ? "bg-emerald-500 animate-pulse" : "bg-rose-500"}`} />
            <span className="text-slate-400 font-medium">Server:</span>
            <span className="text-slate-200 capitalize font-semibold">{serverStatus}</span>
          </div>

          {/* WebSocket connection status */}
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-900/50 border border-slate-800/80 text-xs">
            {wsStatus === "connected" ? (
              <Wifi className="w-3.5 h-3.5 text-cyan-400" />
            ) : (
              <WifiOff className="w-3.5 h-3.5 text-slate-500" />
            )}
            <span className="text-slate-400 font-medium">WebSocket:</span>
            <span className={`font-semibold capitalize ${
              wsStatus === "connected" ? "text-cyan-400" : 
              wsStatus === "connecting" ? "text-yellow-500" : "text-slate-400"
            }`}>
              {wsStatus}
            </span>
          </div>
        </div>
      </header>

      {/* Main Body Grid */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-8 grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        
        {/* Left Side Column: Webcam Capture and Telemetry (7/12 width) */}
        <div className="lg:col-span-7 flex flex-col gap-6 w-full">
          <div className="relative">
            <WebcamCapture 
              onLandmarks={handleLandmarks} 
              onStatusChange={handleStatusChange} 
            />
          </div>

          {/* Device Metrics Card */}
          <div className="grid grid-cols-3 gap-4 bg-slate-900/40 backdrop-blur border border-slate-800/50 p-4 rounded-2xl">
            <div className="flex flex-col p-3 rounded-xl bg-slate-950/40 border border-slate-900">
              <span className="text-[10px] text-slate-400 font-bold uppercase tracking-wider mb-1">Inference FPS</span>
              <div className="flex items-center gap-1.5">
                <Activity className="w-4 h-4 text-cyan-400" />
                <span className="text-lg font-bold text-slate-200">{fps} <span className="text-xs text-slate-500 font-normal">Hz</span></span>
              </div>
            </div>

            <div className="flex flex-col p-3 rounded-xl bg-slate-950/40 border border-slate-900">
              <span className="text-[10px] text-slate-400 font-bold uppercase tracking-wider mb-1">Latency</span>
              <span className="text-lg font-bold text-slate-200">
                {latency > 0 ? `${latency} ms` : "---"}
              </span>
            </div>

            <div className="flex flex-col p-3 rounded-xl bg-slate-950/40 border border-slate-900">
              <span className="text-[10px] text-slate-400 font-bold uppercase tracking-wider mb-1">Hand State</span>
              <div className="flex items-center gap-1.5">
                <Hand className={`w-4 h-4 ${handDetected ? "text-cyan-400" : "text-slate-500"}`} />
                <span className={`text-sm font-bold ${handDetected ? "text-cyan-400" : "text-slate-400"}`}>
                  {handDetected ? "Detected" : "None"}
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Right Side Column: Translation Feed, Sentence & Vocabulary (5/12 width) */}
        <div className="lg:col-span-5 flex flex-col gap-6 w-full">
          
          {/* Active Prediction Monitor */}
          <div className="bg-gradient-to-b from-slate-900/60 to-slate-950/60 backdrop-blur border border-slate-800/80 p-6 rounded-2xl shadow-xl flex flex-col items-center text-center relative overflow-hidden">
            <div className="absolute top-0 right-0 w-24 h-24 bg-cyan-400/5 rounded-full blur-xl pointer-events-none" />
            <span className="text-[11px] text-slate-400 font-bold uppercase tracking-widest mb-2">Live Predicted Sign</span>
            
            {/* Predicted Word Large Display */}
            <div className="h-28 flex items-center justify-center">
              <h2 className="text-6xl font-black tracking-tight text-white font-display select-text">
                {currentLabel}
              </h2>
            </div>

            {/* Confidence Bar */}
            <div className="w-full mt-4">
              <div className="flex justify-between text-xs font-semibold mb-1.5 px-1">
                <span className="text-slate-400">Confidence Score</span>
                <span className={`${confidence >= 0.75 ? "text-cyan-400" : "text-slate-400"}`}>
                  {Math.round(confidence * 100)}%
                </span>
              </div>
              <div className="w-full h-2 bg-slate-950 rounded-full overflow-hidden border border-slate-900 p-[1px]">
                <div 
                  className="h-full bg-gradient-to-r from-cyan-400 to-indigo-500 rounded-full transition-all duration-200" 
                  style={{ width: `${confidence * 100}%` }}
                />
              </div>
            </div>
          </div>

          {/* Sentence Builder Buffer Card */}
          <div className="bg-slate-900/40 backdrop-blur border border-slate-800/50 p-6 rounded-2xl flex flex-col gap-4">
            <div className="flex items-center justify-between">
              <span className="text-[11px] text-slate-400 font-bold uppercase tracking-widest">Compiled Sentence</span>
              
              {/* Speaking Indicator */}
              {isSpeaking && (
                <div className="flex items-center gap-1">
                  <span className="w-1 h-3 bg-cyan-400 rounded-full animate-bounce" />
                  <span className="w-1 h-4 bg-cyan-400 rounded-full animate-bounce [animation-delay:0.15s]" />
                  <span className="w-1 h-3 bg-cyan-400 rounded-full animate-bounce [animation-delay:0.3s]" />
                </div>
              )}
            </div>

            {/* Sentence Box */}
            <div className="min-h-20 max-h-32 p-4 rounded-xl bg-slate-950/60 border border-slate-900 text-lg font-medium text-slate-100 overflow-y-auto select-text">
              {sentence || (
                <span className="text-slate-500 italic text-sm">
                  Sign vocabulary letters or words to build a sentence...
                </span>
              )}
            </div>

            {/* Control buttons */}
            <div className="grid grid-cols-3 gap-3">
              <button
                onClick={handleSpeak}
                disabled={!sentence}
                className="px-3 py-2.5 rounded-xl bg-cyan-500/10 border border-cyan-500/20 text-cyan-400 hover:bg-cyan-500/20 active:bg-cyan-500/30 disabled:opacity-40 disabled:pointer-events-none font-semibold text-xs flex items-center justify-center gap-1.5 transition"
              >
                <Volume2 className="w-4 h-4" />
                Speak
              </button>
              
              <button
                onClick={handleDeleteLastWord}
                disabled={!sentence}
                className="px-3 py-2.5 rounded-xl bg-slate-800/50 border border-slate-700/30 text-slate-300 hover:bg-slate-800 hover:text-white active:bg-slate-950 disabled:opacity-40 disabled:pointer-events-none font-semibold text-xs flex items-center justify-center gap-1.5 transition"
              >
                <CornerDownLeft className="w-4 h-4" />
                Delete
              </button>

              <button
                onClick={handleResetSentence}
                disabled={!sentence}
                className="px-3 py-2.5 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-400 hover:bg-rose-500/20 active:bg-rose-500/30 disabled:opacity-40 disabled:pointer-events-none font-semibold text-xs flex items-center justify-center gap-1.5 transition"
              >
                <Trash2 className="w-4 h-4" />
                Clear
              </button>
            </div>
          </div>

          {/* Interactive Supported Signs Guide */}
          <div className="bg-slate-900/40 backdrop-blur border border-slate-800/50 p-6 rounded-2xl flex flex-col gap-4">
            <div className="flex items-center gap-2 border-b border-slate-800/50 pb-3">
              <BookOpen className="w-4 h-4 text-cyan-400" />
              <span className="text-xs text-slate-200 font-bold uppercase tracking-wider">Supported Vocabulary</span>
            </div>

            <div className="max-h-[160px] overflow-y-auto pr-1">
              <div className="flex flex-wrap gap-1.5">
                {VOCABULARY.map((word) => (
                  <span 
                    key={word}
                    className="px-2 py-1 bg-slate-950/60 border border-slate-900 rounded-lg text-slate-300 text-xs font-mono font-medium hover:border-cyan-500/30 hover:text-white transition duration-150"
                  >
                    {word}
                  </span>
                ))}
              </div>
            </div>
          </div>

        </div>

      </main>

      {/* Footer */}
      <footer className="py-6 border-t border-slate-950 bg-slate-950/20 text-center text-xs text-slate-500 font-medium">
        SignSpeaks Web Interface &bull; June 2026
      </footer>
    </div>
  );
}

export default App;
