import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf

# --- 1. Load the Trained Model ---
try:
    # Load the model you saved
    model = tf.keras.models.load_model('pneumonia_detector_model.keras')
    print("Model loaded successfully!")
except Exception as e:
    messagebox.showerror("Model Load Error", f"Could not load the model. Make sure 'pneumonia_detector_model.keras' is in the same folder.\n\nError: {e}")
    exit()

# Define the class names
class_names = ['NORMAL', 'PNEUMONIA']
IMAGE_SIZE = (128, 128)

# --- 2. Define the Main Prediction Function ---
def predict_image(image_path):
    try:
        # 1. Load the image using PIL
        img = Image.open(image_path).convert('RGB')
        
        # 2. Resize the image
        img = img.resize(IMAGE_SIZE)
        
        # 3. Convert image to numpy array
        img_array = np.array(img)
        
        # 4. Create a "batch" of 1 image
        img_array = np.expand_dims(img_array, axis=0)

        # 5. Make the prediction
        # The model.predict() returns a probability
        prediction = model.predict(img_array)
        
        score = prediction[0][0]
        
        # The sigmoid output is a float (0=Normal, 1=Pneumonia)
        if score > 0.5:
            label = "PNEUMONIA"
            confidence = score * 100
        else:
            label = "NORMAL"
            confidence = (1 - score) * 100
            
        return label, confidence

    except Exception as e:
        messagebox.showerror("Prediction Error", f"Failed to predict image.\n\nError: {e}")
        return None, None

# --- 3. Define the GUI Functions ---
def open_image():
    # Open a file dialog to pick an image
    file_path = filedialog.askopenfilename(
        title="Select an X-Ray Image",
        filetypes=[("Image files", "*.jpeg *.jpg *.png")]
    )
    
    if not file_path:
        return  # User cancelled

    # Update the GUI
    result_label.config(text="Analyzing...", fg="orange")
    
    # Run the prediction
    label, confidence = predict_image(file_path)
    
    if label:
        # Display the result
        if label == "PNEUMONIA":
            result_label.config(text=f"Prediction: {label}\nConfidence: {confidence:.2f}%", fg="red")
        else:
            result_label.config(text=f"Prediction: {label}\nConfidence: {confidence:.2f}%", fg="green")

    # Show the selected image in the GUI
    img = Image.open(file_path)
    img = img.resize((300, 300))
    img_tk = ImageTk.PhotoImage(img)
    
    image_label.config(image=img_tk)
    image_label.image = img_tk # Keep a reference

# --- 4. Set up the Main GUI Window ---
window = tk.Tk()
window.title("AI-driven Medical Diagnosis (Pneumonia)")
window.geometry("500x500")

# Create main frame
main_frame = tk.Frame(window, padx=10, pady=10)
main_frame.pack(fill=tk.BOTH, expand=True)

# Create and pack widgets
open_button = tk.Button(main_frame, text="Upload X-Ray Image", command=open_image, font=("Arial", 14, "bold"), bg="#007BFF", fg="white")
open_button.pack(pady=10, fill=tk.X, expand=True)

image_label = tk.Label(main_frame, text="Your X-Ray will appear here", height=15)
image_label.pack(pady=10, fill=tk.BOTH, expand=True)

result_label = tk.Label(main_frame, text="Prediction: N/A", font=("Arial", 16, "bold"), fg="blue")
result_label.pack(pady=20, fill=tk.X, expand=True)

# --- 5. Start the Application ---
window.mainloop()