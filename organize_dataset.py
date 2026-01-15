"""
Script to help organize your cat pictures into training categories
Run this to sort your catpic images into hana/other_cats/no_cat folders
"""
import os
import shutil
from pathlib import Path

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

def show_image_info(img_path):
    """Display image information"""
    print(f"\n{'='*60}")
    print(f"Image: {img_path.name}")
    print(f"Full path: {img_path}")
    print(f"{'='*60}")

def organize_images():
    """Interactively organize images into categories"""
    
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
    print("Categories:")
    for key, (folder, desc) in CATEGORIES.items():
        if key not in ['s', 'q']:
            print(f"  [{key}] → {folder:12s} - {desc}")
    print(f"  [s] → Skip image")
    print(f"  [q] → Quit\n")
    
    # Counters
    counts = {'hana': 0, 'other_cats': 0, 'no_cat': 0, 'skip': 0}
    
    for idx, img_path in enumerate(images, 1):
        show_image_info(img_path)
        print(f"\nProgress: {idx}/{total}")
        
        # Get user input
        while True:
            choice = input("\nCategory [1=hana, 2=other, 3=no_cat, s=skip, q=quit]: ").strip().lower()
            
            if choice == 'q':
                print(f"\n✅ Organized {sum(counts.values())} images")
                print_summary(counts)
                return
            
            if choice not in CATEGORIES:
                print("Invalid choice! Try again.")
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

def print_summary(counts):
    """Print organization summary"""
    print(f"\n{'='*60}")
    print("Summary:")
    print(f"  Hana (your cat):    {counts['hana']:3d} images")
    print(f"  Other cats:         {counts['other_cats']:3d} images")
    print(f"  No cat:             {counts['no_cat']:3d} images")
    print(f"  Skipped:            {counts['skip']:3d} images")
    print(f"  TOTAL:              {sum(counts.values()):3d} images")
    print(f"{'='*60}")
    
    # Recommendations
    print("\n💡 Recommendations:")
    if counts['hana'] < 100:
        print(f"  ⚠️  You have {counts['hana']} Hana images. Aim for 100-200+")
    if counts['no_cat'] < 50:
        print(f"  ⚠️  You have {counts['no_cat']} no-cat images. Get more negatives!")
    if counts['hana'] > 100 and counts['no_cat'] > 50:
        print("  ✅ Good dataset size! Ready to train!")

if __name__ == "__main__":
    organize_images()
