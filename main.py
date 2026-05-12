import os
import shutil
import time
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.preprocessing import image


# ==========================
# FastAPI Setup
# ==========================
app = FastAPI()
templates = Jinja2Templates(directory="templates")


# ==========================
# CORS Setup
# ==========================
origins = [
    "http://localhost:3000",
    "http://localhost:3001",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:3001",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


# ==========================
# Load Chest X-ray Model
# ==========================
CHEST_XRAY_MODEL_PATH = "Xray_Model.h5"
chest_xray_model = None

try:
    chest_xray_model = tf.keras.models.load_model(CHEST_XRAY_MODEL_PATH)
    print(f"✅ Loaded Chest X-ray model successfully! Input shape: {chest_xray_model.input_shape}")
except Exception as e:
    print(f"❌ Error loading Chest X-ray model: {e}")

# ✅ Alphabetical order — matches Keras class_indices: {'NORMAL': 0, 'PNEUMONIA': 1}
chest_xray_labels = ["NORMAL", "PNEUMONIA"]


# ==========================
# Helper Functions
# ==========================
def save_uploaded_file(file: UploadFile, destination: str):
    with open(destination, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    print(f"📁 File saved at: {destination}")


def preprocess_image_for_model(image_path: str, model, target_size=(224, 224)):
    if model is None:
        raise ValueError("Model not loaded")

    input_channels = model.input_shape[-1]
    color_mode = "grayscale" if input_channels == 1 else "rgb"

    img = image.load_img(image_path, target_size=target_size, color_mode=color_mode)
    img = image.img_to_array(img)

    if img.shape[-1] == 1 and input_channels == 3:
        img = np.repeat(img, 3, axis=-1)

    img = np.expand_dims(img, axis=0)
    img = img / 255.0
    return img


# ==========================
# Routes
# ==========================
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ==========================
# Chest X-ray Endpoint
# ==========================
@app.post("/upload/")
async def upload_chest_xray(data: UploadFile = File(...)):
    try:
        print(f"🫁 CHEST X-RAY endpoint - Received file: {data.filename}")

        if chest_xray_model is None:
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Chest X-ray model not loaded",
                    "prediction": None,
                    "confidence": None,
                    "filename": None,
                    "model_type": "Chest X-ray"
                }
            )

        # Save uploaded file
        timestamp = int(time.time())
        filename = f"{timestamp}_{data.filename}"
        file_location = os.path.join(UPLOAD_DIR, filename)
        save_uploaded_file(data, file_location)

        # Preprocess image
        img = preprocess_image_for_model(file_location, chest_xray_model)
        print(f"📊 Image shape after preprocessing: {img.shape}")

        # Predict
        predictions = chest_xray_model.predict(img)
        print(f"📈 Raw predictions: {predictions}")

        predicted_index = int(np.argmax(predictions, axis=1)[0])
        confidence = float(np.max(predictions)) * 100

        # Determine result
        if confidence < 60.0:
            result = "Uncertain"
            message = "The model could not confidently classify this image. Please consult a doctor."
        elif chest_xray_labels[predicted_index] == "PNEUMONIA":
            result = "PNEUMONIA"
            message = "Signs of Pneumonia detected. Please consult a medical professional immediately."
        else:
            result = "NORMAL"
            message = "No signs of Pneumonia detected. Chest X-ray appears Normal."

        print(f"✅ CHEST X-RAY Prediction: {result}, Confidence: {confidence:.2f}%")

        return JSONResponse(
            content={
                "prediction": result,
                "confidence": f"{confidence:.2f}",
                "filename": filename,
                "model_type": "Chest X-ray",
                "message": message,
                "image_url": f"/uploads/{filename}"
            }
        )

    except Exception as e:
        print(f"❌ CHEST X-RAY UPLOAD ERROR: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "error": str(e),
                "prediction": None,
                "confidence": None,
                "filename": None,
                "model_type": "Chest X-ray"
            }
        )


# ==========================
# Health Check Endpoint
# ==========================
@app.get("/health")
async def health_check():
    return JSONResponse(
        content={
            "status": "healthy",
            "chest_xray_model": "loaded ✅" if chest_xray_model else "not loaded ❌",
            "model_input_shape": str(chest_xray_model.input_shape) if chest_xray_model else "N/A",
            "labels": chest_xray_labels
        }
    )


# ==========================
# Run FastAPI app
# ==========================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
