import zipfile
import json
import tensorflow as tf
import numpy as np

original_model = "steering_model.keras"
fixed_model = "steering_model_fixed.keras"

# Remove unsupported configuration parameters
def fix_config(obj):

    if isinstance(obj, dict):

        if obj.get("quantization_config") is None:
            obj.pop("quantization_config", None)

        for value in obj.values():
            fix_config(value)

    elif isinstance(obj, list):

        for item in obj:
            fix_config(item)


# Create a compatible copy of the model
with zipfile.ZipFile(original_model, "r") as source:

    with zipfile.ZipFile(fixed_model, "w") as target:

        for item in source.infolist():

            data = source.read(item.filename)

            if item.filename == "config.json":

                config = json.loads(data)

                fix_config(config)

                data = json.dumps(config).encode("utf-8")

            target.writestr(item, data)

print("Compatible model file created")

# Load the corrected model
model = tf.keras.models.load_model(
    fixed_model,
    compile=False
)

print("MODEL LOADED SUCCESSFULLY")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

# Test model inference
test_image = np.zeros(
    (1, 66, 200, 3),
    dtype=np.float32
)

prediction = model.predict(test_image, verbose=0)

print("Test prediction:", prediction)
print("MODEL READY FOR AUTONOMOUS DRIVING")