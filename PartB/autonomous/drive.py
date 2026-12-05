import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import socketio
import eventlet
import eventlet.wsgi
import numpy as np
import cv2
import tensorflow as tf
import base64
import io
import csv
import time

from flask import Flask
from PIL import Image

# Initialize communication server
sio = socketio.Server(
    async_mode="eventlet",
    cors_allowed_origins="*",
    always_connect=True,
    logger=False,
    engineio_logger=False
)
app = Flask(__name__)

# Simulator namespace compatibility fix
original_connect = sio._handle_eio_connect

def simulator_connect(eio_sid, environ):
    original_connect(eio_sid, environ)

    sid = sio.manager.sid_from_eio_sid(eio_sid, "/")

    if sid is None:
        sio._handle_connect(eio_sid, "/", None)

sio.eio.on("connect", simulator_connect)


# Load trained CNN model
model = tf.keras.models.load_model(
    "steering_model_fixed.keras",
    compile=False
)

print("CNN MODEL LOADED SUCCESSFULLY")

# Target simulator speed
TARGET_SPEED = 10.0

# Create autonomous driving log
log_file = open(
    "autonomous_driving_log.csv",
    "w",
    newline=""
)

writer = csv.writer(log_file)

writer.writerow([
    "Time",
    "Speed",
    "Predicted_Steering",
    "Throttle"
])

log_file.flush()


# Image preprocessing
def preprocess(image):

    image = np.asarray(image)

    # Same cropping used during training
    image = image[60:-25, :, :]

    # Resize image
    image = cv2.resize(image, (200, 66))

    # Normalize image
    image = image.astype(np.float32) / 255.0

    return np.expand_dims(image, axis=0)


# Send commands to simulator
def send_control(sid, steering, throttle):

    sio.emit(
        "steer",
        data={
            "steering_angle": str(steering),
            "throttle": str(throttle)
        },
        room=sid
    )


# Receive simulator camera data
@sio.on("telemetry")
def telemetry(sid, data):

    if not data:
        sio.emit("manual", data={}, room=sid)
        return

    try:

        speed = float(data["speed"])

        # Decode simulator camera image
        image = Image.open(
            io.BytesIO(
                base64.b64decode(data["image"])
            )
        ).convert("RGB")

        # Prepare CNN input
        processed_image = preprocess(image)

        # Predict steering angle
        steering = float(
            model(processed_image, training=False)
            .numpy()[0][0]
        )

        steering = float(
            np.clip(steering, -1.0, 1.0)
        )

        # Reduce target speed during turns
        target = TARGET_SPEED * (
            1 - 0.5 * abs(steering)
        )

        # Speed controller
        throttle = float(
            np.clip(
                0.1 * (target - speed),
                -0.3,
                0.3
            )
        )

        # Send control commands
        send_control(sid, steering, throttle)

        # Save driving results
        writer.writerow([
            time.time(),
            speed,
            steering,
            throttle
        ])

        log_file.flush()

        print(
            f"Speed: {speed:.2f} | "
            f"Steering: {steering:.4f} | "
            f"Throttle: {throttle:.4f}"
        )

    except Exception as e:

        print("Telemetry error:", e)

        send_control(sid, 0, 0)


# Simulator connection
@sio.on("connect")
def connect(sid, environ, auth=None):

    print("SIMULATOR CONNECTED:", sid)

    send_control(sid, 0.0, 0.2)

    return True

@sio.on("disconnect")
def disconnect(sid):

    print("SIMULATOR DISCONNECTED")


# Start server
if __name__ == "__main__":

    app = socketio.WSGIApp(sio, app)

    print("--------------------------------")
    print("AUTONOMOUS DRIVING SERVER READY")
    print("Listening on port 4567")
    print("Open simulator in Autonomous Mode")
    print("--------------------------------")

    try:

        eventlet.wsgi.server(
            eventlet.listen(("127.0.0.1", 4567)),
            app
        )

    finally:

        log_file.close()
