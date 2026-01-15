"""
Enhanced script to organize cat pictures with IMAGE PREVIEW
Shows the image in a window so you can see it while categorizing
"""
import os
import shutil
from pathlib import Path
import cv2

# Paths
SOURCE_DIR = Path("../catpic")  # Your current catpic folder
DATASET_DIR = Path("./dataset")

# Categories
CATEGORIES = {
    '1': ('hana', 'Your cat Hana'),
    '2': ('other_cats', 'Other cats (not Hana)'),
    '3': ('no_cat', 'Empty/humans/no cat'),
    's': ('skip', 'Skip this image'),
    'q': ('quit', 'Quit')
}

def show_image_preview(img_path):
    """Display image in OpenCV window"""
    try:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"⚠️  Cannot load image: {img_path}")
            return False
        
        # Resize for better viewing (max 800px width)
        height, width = img.shape[:2]
        if width > 800:
            scale = 800 / width
            new_width = 800
            new_height = int(height * scale)
            img = cv2.resize(img, (new_width, new_height))
        
        # Add filename to image
        cv2.putText(img, img_path.name, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Image Preview - Press key in TERMINAL', img)
        cv2.waitKey(1)  # Small delay to render
        return True
    except Exception as e:
        print(f"⚠️  Error displaying image: {e}")
        return False

def organize_images():
    """Interactively organize images into categories with preview"""
    
    if not SOURCE_DIR.exists():
        print(f"Error: Source directory not found: {SOURCE_DIR}")
        return
    
    # Get all images
    images = list(SOURCE_DIR.glob("*.jpg")) + list(SOURCE_DIR.glob("*.png"))
    total = len(images)
    
    if total == 0:
        print("No images found in source directory!")
        return
    
    print(f"\n🐱 Found {total} images to organize\n")
    print("=" * 60)
    print("📸 IMAGE PREVIEW WINDOW will open")
    print("👀 Look at the preview window")
    print("⌨️  Type your choice in THIS TERMINAL")
    print("=" * 60)
    print("\nCategories:")
    for key, (folder, desc) in CATEGORIES.items():
        if key not in ['s', 'q']:
            print(f"  [{key}] → {folder:12s} - {desc}")
    print(f"  [s] → Skip image")
    print(f"  [q] → Quit\n")
    print("=" * 60)
    
    # Counters
    counts = {'hana': 0, 'other_cats': 0, 'no_cat': 0, 'skip': 0}
    
    for idx, img_path in enumerate(images, 1):
        print(f"\n{'='*60}")
        print(f"Image {idx}/{total}: {img_path.name}")
        print(f"{'='*60}")
        
        # Show image preview
        preview_ok = show_image_preview(img_path)
        if not preview_ok:
            print("⚠️  Preview failed - continuing anyway")
        
        # Get user input
        while True:
            choice = input(f"\n[{idx}/{total}] Category [1=hana, 2=other, 3=no_cat, s=skip, q=quit]: ").strip().lower()
            
            if choice == 'q':
                print(f"\n✅ Organized {sum(counts.values())} images")
                print_summary(counts)
                cv2.destroyAllWindows()
                return
            
            if choice not in CATEGORIES:
                print("❌ Invalid choice! Try again.")
                continue
            
            category, _ = CATEGORIES[choice]
            
            if choice == 's':
                counts['skip'] += 1
                print("⏭️  Skipped")
                break
            
            # Copy image to category folder
            dest_folder = DATASET_DIR / category
            dest_folder.mkdir(parents=True, exist_ok=True)
            dest_path = dest_folder / img_path.name
            
            shutil.copy2(img_path, dest_path)
            counts[category] += 1
            print(f"✅ Copied to {category}/")
            break
    
    print(f"\n🎉 All images organized!")
    print_summary(counts)
    cv2.destroyAllWindows()

def print_summary(counts):
    """Print organization summary"""
    print(f"\n{'='*60}")
    print("📊 SUMMARY:")
    print(f"{'='*60}")
    print(f"  Hana (your cat):    {counts['hana']:3d} images")
    print(f"  Other cats:         {counts['other_cats']:3d} images")
    print(f"  No cat:             {counts['no_cat']:3d} images")
    print(f"  Skipped:            {counts['skip']:3d} images")
    print(f"  {'─'*40}")
    print(f"  TOTAL:              {sum(counts.values()):3d} images")
    print(f"{'='*60}")
    
    # Recommendations
    print("\n💡 RECOMMENDATIONS:")
    if counts['hana'] < 100:
        print(f"  ⚠️  You have {counts['hana']} Hana images. Aim for 100-200+")
        print(f"      → Collect {100 - counts['hana']} more Hana photos")
    else:
        print(f"  ✅ Great! {counts['hana']} Hana images is good!")
    
    if counts['no_cat'] < 50:
        print(f"  ⚠️  You have {counts['no_cat']} no-cat images. Aim for 50+")
        print(f"      → Collect {50 - counts['no_cat']} more empty scene photos")
    else:
        print(f"  ✅ Great! {counts['no_cat']} no-cat images is good!")
    
    if counts['hana'] >= 100 and counts['no_cat'] >= 50:
        print("\n  🎉 Excellent dataset! You're ready to train!")
    
    # Balance check
    total_labeled = counts['hana'] + counts['other_cats'] + counts['no_cat']
    if total_labeled > 0:
        hana_pct = (counts['hana'] / total_labeled) * 100
        no_cat_pct = (counts['no_cat'] / total_labeled) * 100
        
        print(f"\n📊 Dataset Balance:")
        print(f"  Hana:     {hana_pct:.1f}%")
        print(f"  No cat:   {no_cat_pct:.1f}%")
        
        if 40 <= hana_pct <= 60:
            print("  ✅ Good balance!")
        else:
            print("  ⚠️  Imbalanced - try to get closer to 50/50")

if __name__ == "__main__":
    try:
        organize_images()
    except KeyboardInterrupt:
        print("\n\n⏸️  Interrupted by user")
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        cv2.destroyAllWindows()
