"""
Apply trained model to video files
Processes video frame-by-frame and detects your cat
"""
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path
import time

# Configuration
MODEL_PATH = Path("../models/cat_detector_v1.tflite")
CLASS_NAMES_PATH = Path("../models/class_names.txt")
CONFIDENCE_THRESHOLD = 0.6  # Only show predictions above 60% confidence

def load_model():
    """Load TFLite model"""
    interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH))
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    return interpreter, input_details, output_details

def load_class_names():
    """Load class names"""
    with open(CLASS_NAMES_PATH, 'r') as f:
        return [line.strip() for line in f.readlines()]

def preprocess_frame(frame, input_shape):
    """Preprocess frame for model input"""
    # Resize to model input size
    height, width = input_shape[1:3]
    resized = cv2.resize(frame, (width, height))
    
    # Convert BGR to RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    # Normalize to [-1, 1] (MobileNetV2 preprocessing)
    normalized = (rgb.astype(np.float32) / 127.5) - 1.0
    
    # Add batch dimension
    return np.expand_dims(normalized, axis=0)

def predict_frame(interpreter, input_details, output_details, frame):
    """Run inference on a single frame"""
    # Preprocess
    input_data = preprocess_frame(frame, input_details[0]['shape'])
    
    # Run inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    
    # Get output
    output = interpreter.get_tensor(output_details[0]['index'])
    return output[0]  # Remove batch dimension

def process_video(video_path, output_path=None, show_preview=True):
    """Process video and detect cat"""
    print(f"\n🎥 Processing video: {video_path}")
    print("=" * 60)
    
    # Load model
    print("📦 Loading model...")
    interpreter, input_details, output_details = load_model()
    class_names = load_class_names()
    print(f"✅ Model loaded. Classes: {class_names}")
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ Error: Could not open video {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📊 Video info:")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps}")
    print(f"   Total frames: {total_frames}")
    
    # Setup output video writer
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        print(f"💾 Saving output to: {output_path}")
    
    # Process frames
    frame_count = 0
    start_time = time.time()
    hana_detections = 0
    
    print("\n🔍 Processing frames...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Run prediction
        predictions = predict_frame(interpreter, input_details, output_details, frame)
        
        # Get top prediction
        class_idx = np.argmax(predictions)
        confidence = predictions[class_idx]
        class_name = class_names[class_idx]
        
        # Track Hana detections
        if class_name == "hana" and confidence > CONFIDENCE_THRESHOLD:
            hana_detections += 1
        
        # Draw prediction on frame
        if confidence > CONFIDENCE_THRESHOLD:
            # Color based on class
            if class_name == "hana":
                color = (0, 255, 0)  # Green
                label = f"HANA! {confidence*100:.1f}%"
            elif class_name == "other_cats":
                color = (0, 165, 255)  # Orange
                label = f"Other Cat {confidence*100:.1f}%"
            else:
                color = (128, 128, 128)  # Gray
                label = f"No Cat {confidence*100:.1f}%"
            
            # Draw banner
            cv2.rectangle(frame, (10, 10), (400, 60), (0, 0, 0), -1)
            cv2.putText(frame, label, (20, 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        # Draw frame counter
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (width-250, height-20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Save frame
        if writer:
            writer.write(frame)
        
        # Show preview
        if show_preview:
            cv2.imshow('Cat Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n⏸️  Stopped by user")
                break
        
        # Progress indicator
        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"   Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")
    
    # Cleanup
    cap.release()
    if writer:
        writer.release()
    if show_preview:
        cv2.destroyAllWindows()
    
    # Statistics
    elapsed = time.time() - start_time
    avg_fps = frame_count / elapsed if elapsed > 0 else 0
    hana_percentage = (hana_detections / frame_count) * 100 if frame_count > 0 else 0
    
    print("\n" + "=" * 60)
    print("📊 Results:")
    print(f"   Frames processed: {frame_count}")
    print(f"   Processing time: {elapsed:.2f}s")
    print(f"   Average FPS: {avg_fps:.1f}")
    print(f"   Hana detected in: {hana_detections} frames ({hana_percentage:.1f}%)")
    print("=" * 60)

def process_live_camera(camera_index=0):
    """Process live camera feed"""
    print(f"\n📹 Starting live camera detection...")
    print("   Press 'q' to quit")
    print("=" * 60)
    
    # Load model
    print("📦 Loading model...")
    interpreter, input_details, output_details = load_model()
    class_names = load_class_names()
    print(f"✅ Model loaded. Classes: {class_names}")
    
    # Open camera
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"❌ Error: Could not open camera {camera_index}")
        return
    
    print("\n🔍 Camera active. Detecting cats...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run prediction
        predictions = predict_frame(interpreter, input_details, output_details, frame)
        
        # Get top prediction
        class_idx = np.argmax(predictions)
        confidence = predictions[class_idx]
        class_name = class_names[class_idx]
        
        # Draw prediction
        if confidence > CONFIDENCE_THRESHOLD:
            if class_name == "hana":
                color = (0, 255, 0)
                label = f"HANA DETECTED! {confidence*100:.1f}%"
            elif class_name == "other_cats":
                color = (0, 165, 255)
                label = f"Other Cat {confidence*100:.1f}%"
            else:
                color = (128, 128, 128)
                label = f"No Cat {confidence*100:.1f}%"
            
            cv2.rectangle(frame, (10, 10), (450, 60), (0, 0, 0), -1)
            cv2.putText(frame, label, (20, 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        # Show all predictions (debug)
        y_offset = 100
        for i, (name, prob) in enumerate(zip(class_names, predictions)):
            text = f"{name}: {prob*100:.1f}%"
            cv2.putText(frame, text, (10, y_offset + i*30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow('Live Cat Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    import sys
    
    if not MODEL_PATH.exists():
        print("❌ Error: Model not found!")
        print(f"   Expected: {MODEL_PATH}")
        print("   Please train the model first using train_model.py")
        exit(1)
    
    print("🐱 Cat Video Detection")
    print("=" * 60)
    print("Choose mode:")
    print("  1. Process video file")
    print("  2. Live camera detection")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == "1":
        video_path = input("Enter video path: ").strip()
        output_path = input("Save output video? (press Enter to skip, or enter path): ").strip()
        
        if not output_path:
            output_path = None
        
        process_video(video_path, output_path)
    
    elif choice == "2":
        process_live_camera()
    
    else:
        print("Invalid choice!")
