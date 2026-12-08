
# ==========================================
# ECOVISION AI - FLASK BACKEND
# ==========================================

import os

# Limit TensorFlow resource usage on Render
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import uuid
import threading

import numpy as np
import tensorflow as tf

from PIL import Image
from flask import Flask, render_template, request, url_for
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model


# ==========================================
# 1. CREATE FLASK APPLICATION
# ==========================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "waste_classifier.keras"
)

CLASS_NAMES_PATH = os.path.join(
    BASE_DIR, "class_names.json"
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR, "static", "uploads"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


# ==========================================
# 2. TENSORFLOW CONFIGURATION
# ==========================================

try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass


# ==========================================
# 3. LOAD CLASS NAMES
# ==========================================

with open(CLASS_NAMES_PATH, "r") as file:

    class_data = json.load(file)

if isinstance(class_data, dict):

    class_names = [
        class_data.get(str(i), class_data.get(i))
        for i in range(len(class_data))
    ]

else:

    class_names = class_data

if not class_names or any(name is None for name in class_names):
    raise ValueError("Invalid class_names.json file")

print("EcoVision AI classes loaded:", class_names)


# ==========================================
# 4. LOAD AI MODEL WHEN REQUIRED
# ==========================================

model = None
model_lock = threading.Lock()


def get_model():

    global model

    if model is None:

        with model_lock:

            if model is None:

                print("Loading EcoVision AI model...")

                model = load_model(
                    MODEL_PATH,
                    compile=False
                )

                print("AI model loaded successfully!")

    return model


# ==========================================
# 5. CHECK IMAGE EXTENSION
# ==========================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ==========================================
# 6. AI WASTE PREDICTION
# ==========================================

def predict_waste(image_path):

    # Load uploaded image
    image = Image.open(image_path).convert("RGB")

    # Resize image to model input size
    image = image.resize((224, 224))

    # Convert image into NumPy array
    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # Get AI model
    ai_model = get_model()

    # Generate prediction
    predictions = ai_model(
        image_array,
        training=False
    ).numpy()[0]

    # Find highest prediction
    best_index = int(np.argmax(predictions))

    best_class = class_names[best_index]

    confidence = float(
        predictions[best_index]
    ) * 100

    # Calculate all category scores
    class_scores = []

    for i, score in enumerate(predictions):

        class_scores.append({

            "class": class_names[i].capitalize(),

            "score": round(
                float(score) * 100,
                2
            )

        })

    # Sort scores from highest to lowest
    class_scores.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return (
        best_class.capitalize(),
        round(confidence, 2),
        class_scores
    )


# ==========================================
# 7. HOME PAGE AND IMAGE UPLOAD
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    # Maintenance mode ON/OFF
    maintenance_mode = os.environ.get(
        "MAINTENANCE_MODE",
        "false"
    ).strip().lower()

    if maintenance_mode == "true":

        return render_template("500.html"), 500

    image_url = None
    message = None
    prediction = None
    confidence = None
    class_scores = None

    if request.method == "POST":

        uploaded_file = (
            request.files.get("image")
            or request.files.get("file")
        )

        if uploaded_file is None or uploaded_file.filename == "":

            message = "Please select an image first."

        elif not allowed_file(uploaded_file.filename):

            message = "Please upload a JPG, JPEG or PNG image."

        else:

            image_path = None

            try:

                # Secure uploaded filename
                filename = secure_filename(
                    uploaded_file.filename
                )

                extension = filename.rsplit(
                    ".", 1
                )[1].lower()

                unique_filename = (
                    str(uuid.uuid4()) + "." + extension
                )

                image_path = os.path.join(
                    UPLOAD_FOLDER,
                    unique_filename
                )

                # Save uploaded image
                uploaded_file.save(image_path)

                # Verify that the uploaded file is a valid image
                with Image.open(image_path) as img:
                    img.verify()

                # Run AI prediction
                (
                    prediction,
                    confidence,
                    class_scores
                ) = predict_waste(image_path)

                # Generate image URL
                image_url = url_for(
                    "static",
                    filename="uploads/" + unique_filename
                )

                message = "Image analyzed successfully!"

                print(
                    "Prediction:",
                    prediction,
                    "Confidence:",
                    confidence
                )

            except Exception as error:

                print(
                    "IMAGE PROCESSING ERROR:",
                    repr(error)
                )

                message = (
                    "Unable to analyze this image. "
                    "Please try another image."
                )

    return render_template(
        "index.html",
        image_url=image_url,
        message=message,
        prediction=prediction,
        confidence=confidence,
        class_scores=class_scores
    )


# ==========================================
# 8. CUSTOM 404 ERROR PAGE
# ==========================================

@app.errorhandler(404)
def page_not_found(error):

    return "404 - Page Not Found", 404


# ==========================================
# 9. CUSTOM 500 ERROR PAGE
# ==========================================

@app.errorhandler(500)
def internal_server_error(error):

    return render_template("500.html"), 500


# ==========================================
# 10. FILE SIZE ERROR
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return (
        "File too large. Please upload an image smaller than 8 MB.",
        413
    )


# ==========================================
# 11. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
    
