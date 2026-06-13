import numpy as np
import base64
import os
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from io import BytesIO
from PIL import Image

# Reduce TensorFlow log noise
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = Flask(__name__)

# Load trained model once at startup
model = load_model("best_model.h5")

# Class labels
class_labels = ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']


# Image preprocessing
def preprocess_image(img):
    img = img.resize((128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    image_data = None
    error = None
    warning = None
    has_tumor = False   

    if request.method == 'POST':
        file = request.files.get('file')

        if not file or file.filename == '':
            error = "Please select an image file."
        else:
            try:
                # Open image safely
                img = Image.open(file.stream).convert("RGB")

                # Convert image to base64 (for displaying in HTML)
                buffered = BytesIO()
                img.save(buffered, format="JPEG")
                image_data = base64.b64encode(buffered.getvalue()).decode()

                # Preprocess and predict
                img_array = preprocess_image(img)
                predictions = model.predict(img_array, verbose=0)

                class_index = np.argmax(predictions)
                confidence = float(np.max(predictions)) * 100

                predicted_class = class_labels[class_index]
                prediction = predicted_class.replace("_", " ").title()

                # 🔥 Tumor detection logic
                if predicted_class != 'no_tumor':
                    has_tumor = True
                else:
                    has_tumor = False

                # Warning for low confidence
                if confidence < 70:
                    warning = "Low confidence prediction. Please verify with a medical expert."
                else:
                    warning = None

            except Exception:
                error = "Invalid image file. Please upload a valid MRI image."

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        image_data=image_data,
        warning=warning,
        error=error,
        has_tumor=has_tumor   
    )


if __name__ == '__main__':
    app.run(debug=True)
#http://127.0.0.1:5000