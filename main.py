import onnxruntime as ort
import numpy as np

# 1. Load O-Net model
onnx_model_path = "onet.onnx"
session = ort.InferenceSession(onnx_model_path)

# 2. Prepare input data
# Example input data, replace with actual preprocessed image data
input_data = np.random.rand(1, 48, 48,3 ).astype(np.float32)

# 3. Run inference
input_name = session.get_inputs()[0].name
outputs = session.run(None, {input_name: input_data})
print("Model outputs:", outputs)
# 4. Process outputs
# Example processing, replace with actual logic based on model outputs
if len(outputs) == 3:
    cls_prob, bbox_reg, landmark_reg = outputs
    print("Class probabilities:", cls_prob)
    print("Bounding box regression:", bbox_reg)
    print("Landmark regression:", landmark_reg)