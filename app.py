import cv2
import numpy as np
from flask import Flask, render_template, Response
from tensorflow.keras.models import load_model

app = Flask(__name__)

print("Loading AI model...")

model = load_model("garbage_model.h5")

categories = ['glass','metal','organic','paper','plastic']

camera = cv2.VideoCapture(0)

print("Model loaded successfully!")

def generate_frames():

    while True:

        success, frame = camera.read()

        if not success:
            break

        img = cv2.resize(frame,(224,224))/255.0

        pred = model.predict(np.expand_dims(img,axis=0),verbose=0)

        label = categories[np.argmax(pred)]

        confidence = np.max(pred)

        text = f"{label} {confidence*100:.1f}%"

        cv2.putText(frame,text,(10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,(0,255,0),2)

        ret, buffer = cv2.imencode('.jpg', frame)

        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route("/")
def dashboard():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":

    print("Starting Flask Server...")

    app.run(host="0.0.0.0",port=5000,debug=True)