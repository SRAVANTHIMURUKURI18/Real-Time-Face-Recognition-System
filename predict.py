import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("keras_model.h5", compile=False)

# Load labels
class_names = open("labels.txt", "r").readlines()

# Open webcam
camera = cv2.VideoCapture(0)

while True:
    ret, image = camera.read()

    # Resize image to 224x224 (Teachable Machine standard)
    image_resized = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)

    # Convert image to array
    image_array = np.asarray(image_resized, dtype=np.float32)

    # Normalize image
    normalized_image_array = (image_array / 127.5) - 1

    # Create input array
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array

    # Predict
    prediction = model.predict(data, verbose=0)
    index = np.argmax(prediction)
    class_name = class_names[index].strip()
    confidence_score = float(prediction[0][index])

    confidence_percent = round(confidence_score * 100, 2)

    # Apply 85% confidence threshold
    if confidence_score > 0.85:
        display_text = f"{class_name} ({confidence_percent}%)"
    else:
        display_text = "Not confident"

    # Show text on webcam window
    cv2.putText(image, display_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2)

    # Show webcam
    cv2.imshow("Teachable Machine Live Prediction", image)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()