from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

model = load_model("Xray_Model.h5")

# ✅ Must match class_indices order printed during training
chest_xray_labels = ["NORMAL", "PNEUMONIA"]

img_path = "dataset/validation/PNEUMONIA/person1950_bacteria_4881.jpeg"

img = image.load_img(img_path, target_size=(224, 224))
img = image.img_to_array(img)
img = np.expand_dims(img, axis=0)
img = img / 255.0

pred = model.predict(img)
predicted_index = int(np.argmax(pred, axis=1)[0])
confidence = float(np.max(pred)) * 100
result = chest_xray_labels[predicted_index]

print(f"Raw predictions: {pred}")
print(f"Predicted: {result} ({confidence:.2f}% confidence)")
