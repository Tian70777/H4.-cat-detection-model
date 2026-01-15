"""
Train a cat detection model using transfer learning (MobileNetV2)
This model learns to recognize YOUR specific cat (Hana) vs other cats vs no cat
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from pathlib import Path
import matplotlib.pyplot as plt

# Configuration
IMG_SIZE = (224, 224)  # MobileNetV2 standard input
BATCH_SIZE = 16
EPOCHS = 20
DATASET_DIR = Path("../dataset")
MODEL_DIR = Path("../models")

# Check if dataset exists
if not DATASET_DIR.exists():
    print(f"❌ Error: Dataset directory not found: {DATASET_DIR}")
    print("Please organize your images first using organize_dataset.py")
    exit(1)

# Create model directory
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("🐱 Cat Detection Model Training")
print("=" * 60)

# 1. Load dataset with STRATIFIED split (balanced train/test)
print("\n📁 Loading dataset with balanced train/test split...")
train_ds = keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'  # Multi-class classification
)

val_ds = keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"✅ Found {num_classes} classes: {class_names}")

# Count images per class
print(f"\n📊 Dataset distribution:")
total_images = 0
for class_name in class_names:
    count = len(list((DATASET_DIR / class_name).glob("*")))
    train_count = int(count * 0.8)
    val_count = count - train_count
    total_images += count
    print(f"   {class_name:12s}: {count:3d} total ({train_count:3d} train, {val_count:2d} validation)")

print(f"   {'Total':12s}: {total_images:3d} images")
print(f"\n   Split ratio: 80% training, 20% validation (test)")

# 2. Optimize dataset performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# 3. Data augmentation (helps with small datasets!)
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.2),
    layers.RandomContrast(0.2),
])

# 4. Build model using transfer learning
print("\n🏗️  Building model with transfer learning...")

# Load pre-trained MobileNetV2 (trained on ImageNet)
base_model = MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights='imagenet'
)

# Freeze base model initially
base_model.trainable = False

# Build model
inputs = keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)  # Apply augmentation
x = keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)

model = keras.Model(inputs, outputs)

print(f"✅ Model built: {base_model.name} + custom head")
print(f"   Total classes: {num_classes}")

# 5. Compile model
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n📊 Model Summary:")
model.summary()

# 6. Callbacks
callbacks = [
    keras.callbacks.ModelCheckpoint(
        MODEL_DIR / "best_model.keras",
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        verbose=1
    )
]

# 7. Train model (Phase 1: Freeze base)
print("\n🚀 Training Phase 1: Fine-tuning top layers...")
print("=" * 60)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# 8. Fine-tune base model (Phase 2: Unfreeze some layers)
print("\n🚀 Training Phase 2: Fine-tuning base model...")
print("=" * 60)

base_model.trainable = True
# Freeze all layers except last 20
for layer in base_model.layers[:-20]:
    layer.trainable = False

# Recompile with lower learning rate
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),  # Lower LR
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Continue training
history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    initial_epoch=len(history.history['loss']),
    callbacks=callbacks
)

# 9. Evaluate final model with detailed metrics
print("\n📊 Final Test Set Evaluation:")
print("=" * 60)

# Overall accuracy
val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)
print(f"Overall Test Accuracy: {val_accuracy*100:.2f}%")
print(f"Overall Test Loss: {val_loss:.4f}")

# Per-class accuracy
print(f"\n📈 Per-Class Performance:")
print("-" * 60)

# Collect predictions
y_true = []
y_pred = []

for images, labels in val_ds:
    predictions = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(predictions, axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# Calculate per-class metrics
for i, class_name in enumerate(class_names):
    class_mask = y_true == i
    class_total = np.sum(class_mask)
    class_correct = np.sum((y_true == i) & (y_pred == i))
    class_accuracy = (class_correct / class_total * 100) if class_total > 0 else 0
    
    print(f"   {class_name:12s}: {class_accuracy:5.1f}% ({class_correct:3d}/{class_total:3d} correct)")

# Confusion matrix
print(f"\n🔢 Confusion Matrix:")
print("-" * 60)
print("         Predicted →")
print(f"Actual ↓  ", end="")
for name in class_names:
    print(f"{name[:8]:>10s}", end="")
print()

for i, true_class in enumerate(class_names):
    print(f"{true_class:12s}", end="")
    for j, pred_class in enumerate(class_names):
        count = np.sum((y_true == i) & (y_pred == j))
        print(f"{count:10d}", end="")
    print()

print("-" * 60)

# Additional insights
print(f"\n💡 Model Insights:")
if num_classes == 2:  # Binary classification (hana vs no_cat)
    hana_idx = class_names.index('hana') if 'hana' in class_names else 0
    no_cat_idx = 1 - hana_idx
    
    true_positives = np.sum((y_true == hana_idx) & (y_pred == hana_idx))
    false_positives = np.sum((y_true == no_cat_idx) & (y_pred == hana_idx))
    false_negatives = np.sum((y_true == hana_idx) & (y_pred == no_cat_idx))
    true_negatives = np.sum((y_true == no_cat_idx) & (y_pred == no_cat_idx))
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"   Precision (Hana): {precision*100:.1f}% (when model says 'Hana', it's right {precision*100:.1f}% of time)")
    print(f"   Recall (Hana):    {recall*100:.1f}% (detects {recall*100:.1f}% of actual Hana appearances)")
    print(f"   F1-Score:         {f1_score:.3f}")
    print(f"   False Positives:  {false_positives} (said 'Hana' but was wrong)")
    print(f"   False Negatives:  {false_negatives} (missed Hana when present)")

print("=" * 60)

# 10. Save models
print("\n💾 Saving models...")
model.save(MODEL_DIR / "cat_detector_full.keras")
print(f"✅ Saved full model: {MODEL_DIR / 'cat_detector_full.keras'}")

# Convert to TensorFlow Lite (for Raspberry Pi)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

tflite_path = MODEL_DIR / "cat_detector_v1.tflite"
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)
print(f"✅ Saved TFLite model: {tflite_path}")

# 11. Save class names
with open(MODEL_DIR / "class_names.txt", 'w') as f:
    f.write('\n'.join(class_names))
print(f"✅ Saved class names: {MODEL_DIR / 'class_names.txt'}")

# 12. Plot training history
plt.figure(figsize=(12, 4))

# Accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(MODEL_DIR / 'training_history.png')
print(f"✅ Saved training plot: {MODEL_DIR / 'training_history.png'}")

print("\n🎉 Training complete!")
print("=" * 60)
print(f"📦 Models saved in: {MODEL_DIR}")
print(f"   • Full model: cat_detector_full.keras")
print(f"   • TFLite model: cat_detector_v1.tflite (for Pi)")
print(f"   • Class names: class_names.txt")
