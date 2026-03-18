import pyttsx3
import threading
import time

class VoiceAlerter:
    def __init__(self, cooldown=3):
        self.engine = pyttsx3.init()
        self.cooldown = cooldown
        self.last_alert_time = 0.0
        self.last_message = ""
        self.lock = threading.Lock()
        
        # Adjust voice properties
        self.engine.setProperty('rate', 150)
        self.engine.setProperty('volume', 1.0)

    def speak(self, message):
        """Internal method to run in a separate thread."""
        try:
            with self.lock:
                self.engine.say(message)
                self.engine.runAndWait()
        except Exception as e:
            print(f"TTS Thread error: {e}")

    def alert(self, label, risk, distance):
        """
        Triggers a voice alert if cooldown and repetition conditions are met.
        Format: "High risk object [label] [distance]"
        """
        current_time = time.time()
        message = f"High risk object {label} {distance}"
        
        # Check cooldown and if it's the same message
        if (current_time - self.last_alert_time >= self.cooldown) or (message != self.last_message):
            if current_time - self.last_alert_time >= self.cooldown:
                self.last_alert_time = current_time
                self.last_message = message
                
                # Run in separate thread to avoid blocking the detection pipeline
                thread = threading.Thread(target=self.speak, args=(message,), daemon=True)
                thread.start()

if __name__ == "__main__":
    # Test script
    alerter = VoiceAlerter()
    print("Testing alert...")
    alerter.alert("car", "High Risk", "Very Close")
    time.sleep(1)
    print("Testing duplicate (should be skipped due to cooldown)...")
    alerter.alert("car", "High Risk", "Very Close")
    time.sleep(4)
    print("Testing after cooldown...")
    alerter.alert("person", "High Risk", "Moderate")
    time.sleep(2)
