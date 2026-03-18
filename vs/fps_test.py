import cv2
import time
from utils.detection import ObjectDetector

def main():
    print("Initializing ObjectDetector... this might take a moment to load the models.")
    detector = ObjectDetector()
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam. Make sure another application isn't using it.")
        return

    print("Starting webcam... (Press 'q' in the video window to quit)")
    
    prev_time = time.time()
    fps = 0
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        # Process the frame using the existing ObjectDetector logic
        processed_frame, alert = detector.process_frame(frame)
        
        # Calculate FPS
        current_time = time.time()
        frame_count += 1
        elapsed_time = current_time - prev_time
        
        # Update FPS display every 0.5 seconds for readability
        if elapsed_time > 0.5:
            fps = frame_count / elapsed_time
            prev_time = current_time
            frame_count = 0
            
            # You can also print it to terminal if needed
            # print(f"Current FPS: {fps:.2f}")
        
        # Draw the FPS counter in the top-left corner
        # Using a black background so the green text is always visible
        (text_width, text_height), _ = cv2.getTextSize(f"FPS: {fps:.1f}", cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        cv2.rectangle(processed_frame, (5, 5), (15 + text_width, 40 + text_height), (0, 0, 0), -1)
        cv2.putText(processed_frame, f"FPS: {fps:.1f}", (10, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        
        # Display the frame
        cv2.imshow('Local FPS Test - Press Q to Quit', processed_frame)
        
        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam stopped.")

if __name__ == "__main__":
    main()
