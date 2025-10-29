import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Define Key Variables ---
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
DATA_DIR = 'chest_xray'
# --- 2. Load the Training Data ---
# We use image_dataset_from_directory to load images from the folders.
# It automatically labels them based on the folder name (NORMAL, PNEUMONIA).
train_dataset = tf.keras.utils.image_dataset_from_directory(
    directory=f"{DATA_DIR}/train",
    labels='inferred',         # Labels are inferred from folder names
    label_mode='binary',      # 'binary' for 2 classes (Normal/Pneumonia)
    image_size=IMAGE_SIZE,    # Resize all images to 128x128
    batch_size=BATCH_SIZE,    # Load images in batches of 32
    shuffle=True              # Shuffle the training data
)

# --- 3. Load the Validation Data ---
# We use the 'val' folder for validation during training.
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    directory=f"{DATA_DIR}/val",
    labels='inferred',
    label_mode='binary',
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False             # No need to shuffle validation data
)

# --- 4. Load the Test Data ---
# We use the 'test' folder to check our final model performance.
test_dataset = tf.keras.utils.image_dataset_from_directory(
    directory=f"{DATA_DIR}/test",
    labels='inferred',
    label_mode='binary',
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# --- 5. Get Class Names ---
class_names = train_dataset.class_names
print(f"Class Names: {class_names}")

# --- 6. Show a Batch of Images (Optional) ---
# Let's see what the data looks like
plt.figure(figsize=(10, 10))
for images, labels in train_dataset.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(class_names[int(labels[i])])
        plt.axis("off")
plt.show()

# --- 7. Optimize Performance (Optional but recommended) ---
# This pre-fetches data to keep the GPU busy
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)
test_dataset = test_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# --- 8. Build the CNN Model ---
# We'll build a slightly larger model for this complex task
model = tf.keras.models.Sequential([
    # Input layer
    tf.keras.layers.Input(shape=(128, 128, 3)),
    
    # Data Augmentation: This prevents "overfitting" by randomly
    # flipping or rotating images during training.
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),

    # Rescale pixel values from 0-255 to 0-1
    tf.keras.layers.Rescaling(1./255),

    # First Convolutional Block
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Second Convolutional Block
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Third Convolutional Block
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Flatten the results
    tf.keras.layers.Flatten(),

    # Fully-connected layer
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.5), # Dropout helps prevent overfitting

    # Output Layer
    # We use 1 neuron and 'sigmoid' activation for binary classification
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# --- 9. Compile the Model ---
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --- 10. Print Model Summary ---
model.summary()

# --- 11. Train the Model ---
print("\nStarting model training...")
# Note: This will take several minutes to run!
history = model.fit(
    train_dataset,
    epochs=10,  # We'll use 10 epochs for a good balance
    validation_data=validation_dataset
)
print("Model training completed.")

# --- 12. Evaluate the Model ---
print("\nEvaluating model on test data...")
test_loss, test_accuracy = model.evaluate(test_dataset)
print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")

# --- 13. Save the Model ---
# This saves the trained model so we can use it in our GUI
model.save('pneumonia_detector_model.keras')
print("Model saved as 'pneumonia_detector_model.keras'")