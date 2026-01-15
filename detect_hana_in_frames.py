"""
Run cat detection model on all extracted frames
Detects Hana in every image and shows results
"""
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path
import json

# Configuration
MODEL_PATH = Path("models/cat_detector_v1.tflite")
EXTRACTED_FRAMES_FOLDER = Path("extracted_frames")

def load_model():
    """Load TFLite model"""
    print("📦 Loading model...")
    interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH))
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"✅ Model loaded from {MODEL_PATH}")
    return interpreter, input_details, output_details

def preprocess_image(image_path, input_shape):
    """Load and preprocess image for model"""
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    # Resize to model input size
    height, width = input_shape[1:3]
    resized = cv2.resize(img, (width, height))
    
    # Convert BGR to RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    # Normalize to [-1, 1] (MobileNetV2 preprocessing)
    normalized = (rgb.astype(np.float32) / 127.5) - 1.0
    
    # Add batch dimension
    return np.expand_dims(normalized, axis=0)

def predict_image(interpreter, input_details, output_details, image_path):
    """Run inference on a single image"""
    # Preprocess
    input_data = preprocess_image(image_path, input_details[0]['shape'])
    
    # Run inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    
    # Get output (probabilities for each class)
    output = interpreter.get_tensor(output_details[0]['index'])
    probabilities = output[0]
    
    # Assuming classes are [hana, no_cat] or similar
    # Class 0 = hana, Class 1 = no_cat
    hana_confidence = probabilities[0]
    is_hana = hana_confidence > 0.5
    
    return {
        'is_hana': bool(is_hana),
        'confidence': float(hana_confidence),
        'probabilities': probabilities.tolist()
    }

def main():
    print("🐱 Hana Detection - Batch Processing")
    print("=" * 60)
    
    # Load model
    interpreter, input_details, output_details = load_model()
    
    # Find all images
    print(f"\n🔍 Searching for images in {EXTRACTED_FRAMES_FOLDER}...")
    image_extensions = ['.jpg', '.jpeg', '.png']
    all_images = []
    
    for ext in image_extensions:
        all_images.extend(EXTRACTED_FRAMES_FOLDER.glob(f"**/*{ext}"))
    
    if not all_images:
        print(f"❌ No images found in {EXTRACTED_FRAMES_FOLDER}")
        return
    
    print(f"✅ Found {len(all_images)} images\n")
    
    # Process each image
    results = []
    hana_count = 0
    
    print("🔍 Running detection on all images...")
    print("-" * 60)
    
    for idx, image_path in enumerate(all_images, 1):
        try:
            result = predict_image(interpreter, input_details, output_details, image_path)
            
            # Add image path to result
            result['image'] = str(image_path.name)
            result['full_path'] = str(image_path)
            results.append(result)
            
            if result['is_hana']:
                hana_count += 1
            
            # Print progress every 10 images
            if idx % 10 == 0:
                print(f"  Processed {idx}/{len(all_images)} images... ({hana_count} with Hana)")
            
            # Show individual results for first 5 images
            if idx <= 5:
                status = "✅ Hana" if result['is_hana'] else "❌ No Hana"
                print(f"  [{idx}] {image_path.name}")
                print(f"      {status} (Confidence: {result['confidence']*100:.1f}%)")
        
        except Exception as e:
            print(f"  ❌ Error processing {image_path.name}: {e}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("📊 DETECTION SUMMARY")
    print("=" * 60)
    print(f"Total images analyzed: {len(results)}")
    print(f"✅ Hana detected: {hana_count} images ({hana_count/len(results)*100:.1f}%)")
    print(f"❌ No Hana: {len(results) - hana_count} images ({(len(results)-hana_count)/len(results)*100:.1f}%)")
    
    # Calculate average confidence for Hana detections
    hana_results = [r for r in results if r['is_hana']]
    if hana_results:
        avg_confidence = sum(r['confidence'] for r in hana_results) / len(hana_results)
        print(f"\nAverage confidence (Hana detections): {avg_confidence*100:.1f}%")
    
    # Save detailed results
    output_file = "detection_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Detailed results saved to: {output_file}")
    
    # Show images with highest Hana confidence
    print("\n🏆 Top 5 Hana detections:")
    print("-" * 60)
    top_hana = sorted([r for r in results if r['is_hana']], 
                      key=lambda x: x['confidence'], reverse=True)[:5]
    
    for idx, result in enumerate(top_hana, 1):
        print(f"{idx}. {result['image']}")
        print(f"   Confidence: {result['confidence']*100:.1f}%")
    
    print("\n✅ Detection complete!\n")

if __name__ == "__main__":
    main()
