import cv2
import time
import argparse
import os
from src.stream_loader import StreamLoader
from src.vlm_engine import SafetySentinel

def main():
    parser = argparse.ArgumentParser(description="Edge-Native VLM Sentinel")
    parser.add_argument("--source", type=str, default="0", help="Video source (0 for webcam, or path to video file)")
    parser.add_argument("--prompt", type=str, default="Is there a safety violation?", help="Prompt for the VLM")
    parser.add_argument("--no-mock", action="store_true", help="Disable mock mode and use real model")
    parser.add_argument("--headless", action="store_true", help="Run in headless mode (no display window)")
    args = parser.parse_args()
    
    # Auto-detect headless mode if no display available
    headless = args.headless or os.environ.get("DISPLAY") is None

    # Handle numeric source for webcam
    source = args.source
    if source.isdigit():
        source = int(source)

    print(f"Initializing StreamLoader with source: {source}")
    try:
        loader = StreamLoader(source=source).start()
    except ValueError as e:
        print(e)
        return
    
    print(f"Initializing SafetySentinel (Mock Mode: {not args.no_mock})...")
    sentinel = SafetySentinel(mock_mode=not args.no_mock)

    fps_start_time = time.time()
    fps_frame_count = 0
    fps = 0

    print("Starting main loop. Press 'q' to quit.")
    
    try:
        while True:
            frame = loader.read()
            
            if frame is None:
                # If stream stopped or no frame yet
                if loader.stopped:
                    break
                time.sleep(0.001)
                continue

            # Analyze frame
            violation, annotated_frame, message = sentinel.analyze_frame(frame, args.prompt)

            # Calculate FPS
            fps_frame_count += 1
            if time.time() - fps_start_time > 1.0:
                fps = fps_frame_count / (time.time() - fps_start_time)
                fps_frame_count = 0
                fps_start_time = time.time()

            # Overlays
            # FPS
            cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Alert
            if violation:
                cv2.putText(annotated_frame, "ALERT: SAFETY VIOLATION", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            
            # Message
            cv2.putText(annotated_frame, message, (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            if not headless:
                cv2.imshow("VLM Sentinel Edge", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                # In headless mode, just print status periodically
                if violation:
                    print(f"[ALERT] {message} | FPS: {fps:.1f}")
                
    except KeyboardInterrupt:
        pass
    finally:
        loader.release()
        if not headless:
            cv2.destroyAllWindows()
        print("Exiting...")

if __name__ == "__main__":
    main()
