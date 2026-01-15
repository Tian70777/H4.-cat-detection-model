"""
HOW TO USE CAT DETECTOR IN YOUR PROJECT
========================================

This shows different ways to integrate the cat detector into your existing project.
"""

from cat_detector import CatDetector
from pathlib import Path

# ============================================================================
# OPTION 1: Simple Integration - Check if Hana is in video
# ============================================================================

def simple_integration_example():
    """Simplest way to use in your project"""
    
    # 1. Initialize detector (do this ONCE at startup)
    detector = CatDetector(model_path="models/cat_detector_v1.tflite")
    
    # 2. When new video is captured, check if Hana is present
    video_path = "path/to/new_video.h264"
    
    is_hana_present = detector.quick_check(video_path)
    
    if is_hana_present:
        print("✅ Hana detected! Send notification/save video/etc.")
        # Your code here: send alert, save to database, etc.
    else:
        print("❌ No Hana detected. Delete video/ignore/etc.")
        # Your code here: delete video, skip processing, etc.


# ============================================================================
# OPTION 2: Detailed Analysis - Get statistics
# ============================================================================

def detailed_analysis_example():
    """Get detailed statistics about video"""
    
    detector = CatDetector(model_path="models/cat_detector_v1.tflite")
    
    video_path = "path/to/new_video.h264"
    
    # Analyze video
    result = detector.analyze_video(video_path, confidence_threshold=0.7)
    
    print(f"Video: {result['video_name']}")
    print(f"Duration: {result['duration_seconds']:.1f}s")
    print(f"Hana detected: {result['hana_detected']}")
    print(f"Hana in {result['hana_percentage']:.1f}% of frames")
    print(f"Confidence: {result['max_confidence']*100:.1f}%")
    
    # Use in your project
    if result['hana_detected'] and result['hana_percentage'] > 10:
        print("Significant Hana activity! Save video.")
        # Your code: save to important videos folder
    elif result['hana_detected']:
        print("Brief Hana appearance")
        # Your code: save to temporary folder
    else:
        print("No Hana, delete video")
        # Your code: delete video


# ============================================================================
# OPTION 3: Frame-by-Frame Processing
# ============================================================================

def frame_by_frame_example():
    """Process video frame by frame (for real-time or custom logic)"""
    
    import cv2
    
    detector = CatDetector(model_path="models/cat_detector_v1.tflite")
    
    video_path = "path/to/new_video.h264"
    cap = cv2.VideoCapture(video_path)
    
    frame_count = 0
    hana_frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Predict every 30th frame (adjust as needed)
        if frame_count % 30 == 0:
            result = detector.predict_frame(frame)
            
            if result['class'] == 'hana' and result['confidence'] > 0.7:
                print(f"Frame {frame_count}: Hana detected! ({result['confidence']*100:.1f}%)")
                hana_frames.append(frame_count)
                
                # Your custom logic here:
                # - Save this frame as image
                # - Trigger event
                # - Update database
        
        frame_count += 1
    
    cap.release()
    
    print(f"Total frames with Hana: {len(hana_frames)}")


# ============================================================================
# OPTION 4: Batch Processing - Multiple Videos
# ============================================================================

def batch_processing_example():
    """Process multiple videos at once"""
    
    detector = CatDetector(model_path="models/cat_detector_v1.tflite")
    
    # Get all H264 videos from folder
    video_folder = Path("path/to/video/folder")
    videos = list(video_folder.glob("*.h264")) + list(video_folder.glob("*.mp4"))
    
    hana_videos = []
    no_hana_videos = []
    
    for video in videos:
        result = detector.analyze_video(video)
        
        if result['hana_detected']:
            hana_videos.append(video)
            print(f"✅ {video.name}: Hana detected ({result['hana_percentage']:.1f}% of frames)")
        else:
            no_hana_videos.append(video)
            print(f"❌ {video.name}: No Hana")
    
    print(f"\nSummary:")
    print(f"Videos with Hana: {len(hana_videos)}")
    print(f"Videos without Hana: {len(no_hana_videos)}")
    
    # Your code: delete no_hana_videos, save hana_videos, etc.


# ============================================================================
# OPTION 5: Integration with Your Existing Code
# ============================================================================

class YourExistingProject:
    """Example of integrating into your existing project class"""
    
    def __init__(self):
        # Initialize your existing stuff
        self.video_folder = Path("videos")
        
        # Add cat detector
        self.cat_detector = CatDetector(model_path="models/cat_detector_v1.tflite")
        print("Cat detector initialized!")
    
    def on_video_captured(self, video_path):
        """
        Called when Pi camera captures new video
        This is where you integrate the detector
        """
        print(f"New video captured: {video_path}")
        
        # Check if Hana is present
        is_hana = self.cat_detector.quick_check(video_path, confidence_threshold=0.7)
        
        if is_hana:
            print("✅ Hana detected! Processing...")
            self.handle_hana_video(video_path)
        else:
            print("❌ No Hana. Deleting video...")
            self.delete_video(video_path)
    
    def handle_hana_video(self, video_path):
        """Your logic for videos with Hana"""
        # Example:
        # - Save to database
        # - Send notification
        # - Upload to cloud
        # - Extract frames
        # - etc.
        pass
    
    def delete_video(self, video_path):
        """Your logic for videos without Hana"""
        # Example: delete video to save space
        pass


# ============================================================================
# QUICK REFERENCE
# ============================================================================

"""
QUICK REFERENCE FOR YOUR PROJECT:

1. Initialize (do ONCE at startup):
   detector = CatDetector(model_path="models/cat_detector_v1.tflite")

2. Check video (simple yes/no):
   is_hana = detector.quick_check("video.h264")

3. Detailed analysis:
   result = detector.analyze_video("video.h264")
   result['hana_detected']  # True/False
   result['hana_percentage']  # % of frames with Hana
   result['max_confidence']  # Highest confidence score

4. Frame-by-frame:
   result = detector.predict_frame(frame)
   result['class']  # 'hana' or 'no_cat'
   result['confidence']  # 0.0 to 1.0

TYPICAL WORKFLOW:
1. Pi camera records video
2. Pass video path to detector.quick_check()
3. If True: save/process video
4. If False: delete video
"""

if __name__ == "__main__":
    # Run examples
    print("Choose an example:")
    print("1. Simple integration")
    print("2. Detailed analysis")
    print("3. Frame-by-frame")
    print("4. Batch processing")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        simple_integration_example()
    elif choice == "2":
        detailed_analysis_example()
    elif choice == "3":
        frame_by_frame_example()
    elif choice == "4":
        batch_processing_example()
