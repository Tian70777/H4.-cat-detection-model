# 🐱 Cat Detection Model (Hana Detector)

Train a custom AI model to detect your specific cat in photos and videos from a fixed Pi camera angle.

## 📋 What This Project Does

- ✅ Train on **photos** from your Pi camera
- ✅ Apply model to **videos** (frame-by-frame detection)
- ✅ Distinguish between **your cat (Hana)**, **other cats**, and **no cat**
- ✅ Works on **Raspberry Pi** (TFLite model)
- ✅ Uses **transfer learning** (efficient for small datasets)

## 🧠 What the Model Learns

The model learns **visual features**, not just colors:
- 🔹 Cat shapes (ears, tail, body silhouette)
- 🔹 Fur textures and patterns
- 🔹 Pose variations
- 🔹 Edge detection
- 🔹 Spatial relationships

**Not color-based!** It learns cat-specific features.

## 📊 Dataset Requirements

### Current Status
- 📁 You have **~106 images** from Pi camera

### Recommendations

| Category | Minimum | Good | Ideal |
|----------|---------|------|-------|
| **Hana** (your cat) | 50+ | 100+ | 200+ |
| **Other cats** | 20+ | 50+ | 100+ |
| **No cat** | 30+ | 50+ | 100+ |

### About Mobile Photos
- ✅ **Can help** if using transfer learning
- ⚠️ **But** Pi camera photos are MORE valuable
- 💡 **Why?** Your camera has fixed angle/lighting - training on similar data works best
- 🎯 **Use mobile photos only if** they're from similar angles/lighting

### Tips for More Data
1. 📸 Capture Hana at different times of day (lighting variations)
2. 🐱 Different poses (sitting, standing, walking, lying down)
3. 🌙 Include some dark/evening shots
4. 👥 Include cat+human scenarios
5. ⛔ Include empty scenes (no cat) as negatives

## 🚀 Quick Start

### 1. Organize Your Dataset

```bash
cd cat-detection-model
python organize_dataset.py
```

This interactive script will:
- Show each image from `catpic/`
- Ask you to categorize it:
  - `1` = Hana (your cat)
  - `2` = Other cats
  - `3` = No cat / empty / humans
- Copy images to the correct folders

### 2. Install Dependencies

```bash
pip install tensorflow opencv-python numpy matplotlib pillow
```

Or with conda:
```bash
conda install tensorflow opencv numpy matplotlib pillow
```

### 3. Train the Model

```bash
cd training
python train_model.py
```

This will:
- ✅ Load your organized dataset
- ✅ Apply data augmentation (helps with small datasets!)
- ✅ Use **transfer learning** (MobileNetV2 pre-trained on ImageNet)
- ✅ Train for ~40 epochs (20 + 20 fine-tuning)
- ✅ Save models:
  - `cat_detector_full.keras` (full TensorFlow model)
  - `cat_detector_v1.tflite` (for Raspberry Pi)
  - `class_names.txt` (class labels)

**Training time:** ~10-30 minutes (depends on GPU/CPU)

### 4. Test on Videos

```bash
cd training
python apply_to_video.py
```

Choose:
- **Option 1:** Process a video file
- **Option 2:** Live camera detection

## 📁 Project Structure

```
cat-detection-model/
├── dataset/                    ← Organized training images
│   ├── hana/                   ← Your cat photos
│   ├── other_cats/             ← Other cats
│   └── no_cat/                 ← Empty scenes / humans
├── training/
│   ├── train_model.py          ← Train the model
│   └── apply_to_video.py       ← Apply to videos/camera
├── models/                     ← Saved models
│   ├── cat_detector_full.keras
│   ├── cat_detector_v1.tflite  ← For Raspberry Pi
│   └── class_names.txt
├── organize_dataset.py         ← Organize images
└── README.md                   ← This file
```

## 🎓 How Transfer Learning Works

Instead of training from scratch (needs 1000s of images), we:

1. **Start with MobileNetV2** pre-trained on 1.4M images (ImageNet)
   - Already knows: edges, textures, shapes, objects
2. **Freeze base layers** (keep learned features)
3. **Add custom head** for your 3 classes
4. **Fine-tune top layers** on your cat photos
5. **Unfreeze some layers** for final tuning

Result: **Good accuracy with just 100-200 images!**

## 🔧 Model Architecture

```
Input (224x224x3)
    ↓
Data Augmentation (random flip, rotate, zoom, brightness)
    ↓
MobileNetV2 Base (pre-trained, frozen)
    ↓
Global Average Pooling
    ↓
Dropout (0.2)
    ↓
Dense (3 classes, softmax)
    ↓
Output: [hana_prob, other_cats_prob, no_cat_prob]
```

## 📹 Train on Photos, Apply to Videos?

**YES!** This works perfectly because:

1. Videos are just sequences of frames (photos)
2. The model processes each frame independently
3. Since your Pi camera has a **fixed angle**, training photos match video frames
4. Frame-by-frame detection is standard for video analysis

**Process:**
```
Video → Extract Frames → Run Model → Detect Cat per Frame
```

## 🎯 Expected Performance

With **100+ images per class**:
- ✅ Validation accuracy: **80-95%**
- ✅ Good generalization to new Pi camera footage
- ⚠️ May struggle with very different lighting/angles

With **50-100 images per class**:
- ⚠️ Accuracy: **70-85%**
- ⚠️ May overfit (works on training, struggles on new data)

## 🐛 Troubleshooting

### Model accuracy too low?
- 📸 Collect more training images (especially hard cases)
- ⚖️ Balance classes (equal images per category)
- 🔄 More data augmentation
- ⏱️ Train longer (more epochs)

### False positives (detects cat when none present)?
- 📂 Add more "no_cat" images
- 🎯 Include diverse empty scenes

### Doesn't recognize Hana?
- 📸 More Hana photos in various poses
- 💡 Include different lighting conditions
- 🔍 Check if Hana looks similar to "other_cats" category

### Too slow on Raspberry Pi?
- ✅ Already using TFLite (optimized)
- 🔻 Reduce frame rate (process every Nth frame)
- 🔻 Use smaller input size (160x160 instead of 224x224)

## 📚 Next Steps

1. ✅ **Organize your 106 images** → Use `organize_dataset.py`
2. ✅ **Train model** → `python train_model.py`
3. ✅ **Test on video** → `python apply_to_video.py`
4. 📸 **Collect more data** if accuracy is low
5. 🔄 **Retrain** with more data
6. 🚀 **Deploy to Raspberry Pi** (use `.tflite` model)

## 💡 Key Insights

1. **Photos → Videos works!** Same concept, frame-by-frame
2. **Transfer learning is powerful** - you don't need 1000s of images
3. **Model learns features, not just colors** - shapes, textures, patterns
4. **Fixed camera angle helps** - training data matches deployment
5. **Mobile photos: optional** - Pi camera data is better for your use case
6. **Data quality > quantity** - 100 good varied images > 500 similar ones

## 🙋 Questions?

- **Q: Can I add more images later?**  
  A: Yes! Just add to dataset folders and retrain.

- **Q: Will it work on different angles?**  
  A: Not well. Model learns this specific angle. Different angle = different features.

- **Q: Can I detect other objects?**  
  A: Yes! Just organize images into different categories and retrain.

- **Q: How to deploy on Raspberry Pi?**  
  A: Use the `.tflite` model with `apply_to_video.py` on your Pi.

---

**Good luck with your cat detector! 🐱🎉**
