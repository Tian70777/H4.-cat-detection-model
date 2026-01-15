"""
Extract frames (photos) from video files for training dataset
Supports: MP4, H264, AVI, MOV, and most video formats
"""
import cv2
import os
from pathlib import Path

def extract_frames(video_path, output_folder, frame_interval=30, max_frames=None):
    """
    Extract frames from video file
    
    Args:
        video_path: Path to video file
        output_folder: Where to save extracted frames
        frame_interval: Extract every Nth frame (30 = 1 frame per second at 30fps)
        max_frames: Maximum number of frames to extract (None = all)
    """
    # Open video
    video_path = Path(video_path)
    if not video_path.exists():
        print(f"❌ Error: Video file not found: {video_path}")
        return
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ Error: Cannot open video file: {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    # Auto-calculate interval if max_frames is set
    if max_frames and total_frames > 0:
        # Calculate interval to get exactly max_frames (or close to it)
        frame_interval = max(1, total_frames // max_frames)
    
    print(f"\n📹 Video: {video_path.name}")
    print(f"   FPS: {fps}")
    print(f"   Total frames: {total_frames}")
    print(f"   Duration: {duration:.1f}s")
    print(f"   Target frames to extract: {max_frames if max_frames else 'all'}")
    print(f"   Extracting every {frame_interval} frames")
    
    # Create output folder
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Extract frames
    frame_count = 0
    saved_count = 0
    
    print(f"\n🎬 Extracting frames...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Extract every Nth frame
        if frame_count % frame_interval == 0:
            # Generate filename
            timestamp = frame_count / fps if fps > 0 else frame_count
            filename = f"{video_path.stem}_frame_{frame_count:05d}_t{timestamp:.2f}s.jpg"
            output_path = output_folder / filename
            
            # Save frame
            cv2.imwrite(str(output_path), frame)
            saved_count += 1
            
            if saved_count % 10 == 0:
                print(f"   Extracted {saved_count} frames...")
            
            # Check max frames limit
            if max_frames and saved_count >= max_frames:
                print(f"   Reached max frames limit ({max_frames})")
                break
        
        frame_count += 1
    
    cap.release()
    
    print(f"\n✅ Extraction complete!")
    print(f"   Total frames extracted: {saved_count}")
    print(f"   Saved to: {output_folder}")
    print(f"   (~{saved_count / duration:.1f} frames per second)" if duration > 0 else "")

def batch_extract_videos(video_folder, output_folder, frame_interval=30):
    """
    Extract frames from all videos in a folder
    
    Args:
        video_folder: Folder containing video files
        output_folder: Where to save extracted frames
        frame_interval: Extract every Nth frame
    """
    video_folder = Path(video_folder)
    
    # Find all video files
    video_extensions = ['.mp4', '.h264', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    video_files = []
    for ext in video_extensions:
        video_files.extend(video_folder.glob(f"*{ext}"))
        video_files.extend(video_folder.glob(f"*{ext.upper()}"))
    
    if not video_files:
        print(f"❌ No video files found in: {video_folder}")
        return
    
    print(f"🎥 Found {len(video_files)} video files")
    print("=" * 60)
    
    for idx, video_file in enumerate(video_files, 1):
        print(f"\n[{idx}/{len(video_files)}]")
        extract_frames(video_file, output_folder, frame_interval)
        print("-" * 60)
    
    print(f"\n🎉 All videos processed!")

def interactive_mode():
    """Interactive mode for extracting frames"""
    print("🎬 Video Frame Extractor")
    print("=" * 60)
    print("Supported formats: MP4, H264, AVI, MOV, MKV, FLV, WMV")
    print("=" * 60)
    
    # Get mode
    print("\nChoose mode:")
    print("  1. Extract from single video")
    print("  2. Extract from all videos in folder")
    
    mode = input("\nEnter choice (1 or 2): ").strip()
    
    if mode == "1":
        # Single video mode
        print("\n📹 Enter video path:")
        print("   Examples:")
        print("   - video.mp4")
        print("   - C:\\Users\\twan\\Videos\\cat.mp4")
        print("   - ../videos/cat.h264")
        video_path = input("\nVideo file: ").strip().strip('"')
        
        output_folder = input("Output folder (press Enter for 'extracted_frames'): ").strip()
        if not output_folder:
            output_folder = "extracted_frames"
        
        # Max frames
        print("\n📊 How many frames to extract?")
        max_frames_input = input("Max frames (press Enter for 10): ").strip()
        max_frames = int(max_frames_input) if max_frames_input else 10
        
        # Frame interval
        print("\n⏱️ Frame extraction interval:")
        print("  1 = Every frame (most frames)")
        print("  10 = Every 10th frame")
        print("  30 = Every 30th frame (~1 per second at 30fps)")
        
        interval = input(f"\nFrame interval (press Enter for auto): ").strip()
        if interval:
            interval = int(interval)
        else:
            # Auto-calculate interval to get desired max_frames
            interval = None  # Will be calculated
        
        extract_frames(video_path, output_folder, interval if interval else 1, max_frames)
    
    elif mode == "2":
        # Batch mode
        print("\n📁 Enter folder containing videos:")
        print("   Examples:")
        print("   - videos")
        print("   - C:\\Users\\twan\\Videos")
        print("   - ../recordings")
        video_folder = input("\nVideo folder: ").strip().strip('"')
        
        output_folder = input("Output folder (press Enter for 'extracted_frames'): ").strip()
        if not output_folder:
            output_folder = "extracted_frames"
        
        max_frames_input = input("\nMax frames per video (press Enter for 10): ").strip()
        max_frames = int(max_frames_input) if max_frames_input else 10
        
        interval = input("Frame interval (press Enter for 30): ").strip()
        interval = int(interval) if interval else 30
        
        # Process each video
        video_folder = Path(video_folder)
        video_extensions = ['.mp4', '.h264', '.avi', '.mov', '.mkv', '.flv', '.wmv']
        video_files = []
        for ext in video_extensions:
            video_files.extend(video_folder.glob(f"*{ext}"))
            video_files.extend(video_folder.glob(f"*{ext.upper()}"))
        
        if not video_files:
            print(f"❌ No video files found in: {video_folder}")
            return
        
        print(f"\n🎥 Found {len(video_files)} video files")
        print("=" * 60)
        
        for idx, video_file in enumerate(video_files, 1):
            print(f"\n[{idx}/{len(video_files)}]")
            extract_frames(video_file, output_folder, interval, max_frames)
            print("-" * 60)
        
        print(f"\n🎉 All videos processed!")
    
    else:
        print("Invalid choice!")

if __name__ == "__main__":
    import sys
    
    # Check if using simple batch mode (process folder with defaults)
    if len(sys.argv) > 1 and sys.argv[1] == "--batch":
        # Simple batch mode: extract_frames_from_video.py --batch video_folder output_folder
        video_folder = sys.argv[2] if len(sys.argv) > 2 else "catvediofortrainnig"
        output_folder = sys.argv[3] if len(sys.argv) > 3 else "extracted_frames"
        max_frames = 10  # Default to 10 frames per video
        interval = 1     # Will be auto-calculated per video based on max_frames
        
        print("🎬 BATCH MODE: Processing all videos in folder")
        print("=" * 60)
        print(f"Video folder: {video_folder}")
        print(f"Output folder: {output_folder}")
        print(f"Max frames per video: {max_frames}")
        print("=" * 60)
        
        video_folder = Path(video_folder)
        if not video_folder.exists():
            print(f"❌ Error: Folder not found: {video_folder}")
        else:
            video_extensions = ['.mp4', '.h264', '.avi', '.mov', '.mkv', '.flv', '.wmv']
            video_files = []
            for ext in video_extensions:
                video_files.extend(video_folder.glob(f"*{ext}"))
                video_files.extend(video_folder.glob(f"*{ext.upper()}"))
            
            if not video_files:
                print(f"❌ No video files found in: {video_folder}")
            else:
                print(f"\n🎥 Found {len(video_files)} video files\n")
                
                for idx, video_file in enumerate(video_files, 1):
                    print(f"[{idx}/{len(video_files)}]")
                    extract_frames(video_file, output_folder, interval, max_frames)
                    print("-" * 60)
                
                print(f"\n🎉 All videos processed!")
                print(f"📁 All frames saved to: {output_folder}")
    
    elif len(sys.argv) > 1:
        # Command line mode
        video_path = sys.argv[1]
        output_folder = sys.argv[2] if len(sys.argv) > 2 else "extracted_frames"
        frame_interval = int(sys.argv[3]) if len(sys.argv) > 3 else 30
        max_frames = int(sys.argv[4]) if len(sys.argv) > 4 else None
        
        extract_frames(video_path, output_folder, frame_interval, max_frames)
    else:
        # Interactive mode
        interactive_mode()
