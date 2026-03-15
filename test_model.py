from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

model = load_model("Xray_Model.h5")
img_path = "dataset/validation/PNEUMONIA/person1950_bacteria_4881.jpeg"  # Use a valid path

img = image.load_img(img_path, target_size=(224,224))
img = image.img_to_array(img)
img = np.expand_dims(img, axis=0)
img = img / 255.0

pred = model.predict(img)
print(pred)
