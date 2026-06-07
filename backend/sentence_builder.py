class SentenceBuilder:
    def __init__(self, hold_threshold=15, cooldown_threshold=20, confidence_threshold=0.75):
        self.words = []
        self.current_sentence = ""
        
        # State variables
        self.hold_counter = 0
        self.cooldown_counter = 0
        self.prev_label = None
        
        # Configuration thresholds
        self.HOLD_THRESHOLD = hold_threshold
        self.COOLDOWN_THRESHOLD = cooldown_threshold
        self.CONFIDENCE_THRESHOLD = confidence_threshold

    def add_prediction(self, label, confidence):
        """
        Receives prediction for a frame, applies hold/cooldown logic, 
        and updates the sentence buffer if committed.
        """
        # 1. Decrement cooldown if active
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            # While in cooldown, we ignore new predictions to prevent double-appends
            return self.get_sentence()
            
        # 2. Check confidence threshold
        if confidence < self.CONFIDENCE_THRESHOLD:
            # Drop in confidence resets current hold state
            self.hold_counter = 0
            self.prev_label = None
            return self.get_sentence()
            
        # 3. Check for consecutive predictions
        if label == self.prev_label:
            self.hold_counter += 1
            if self.hold_counter >= self.HOLD_THRESHOLD:
                # Commit the predicted sign to the sentence
                self.words.append(label)
                self.current_sentence = " ".join(self.words)
                
                # Activate cooldown and reset hold counter
                self.cooldown_counter = self.COOLDOWN_THRESHOLD
                self.hold_counter = 0
                self.prev_label = None  # Force re-evaluation of label sequence
        else:
            # Label changed; reset hold counter and track new label
            self.hold_counter = 1
            self.prev_label = label
            
        return self.get_sentence()
        
    def delete_last_word(self):
        """Removes the last committed word from the sentence."""
        if self.words:
            self.words.pop()
            self.current_sentence = " ".join(self.words)
        return self.get_sentence()
        
    def reset(self):
        """Clears all counters and sentence history."""
        self.words = []
        self.current_sentence = ""
        self.hold_counter = 0
        self.cooldown_counter = 0
        self.prev_label = None
        return self.get_sentence()
        
    def get_sentence(self):
        """Returns the current accumulated sentence."""
        return self.current_sentence
