import onnxruntime as ort
import numpy as np
import cv2
from onnx_runner import load_model
from time import time
from ultralytics import YOLO


# 1. Load O-Net model
onnx_model_path = "onet.onnx"
session = ort.InferenceSession(onnx_model_path)

# 2. Prepare input data
# Example input data, replace with actual preprocessed image data
# input_data = np.random.rand(1, 48, 48,3 ).astype(np.float32)

# 2. Prepare input (example: crop face and resize to 48x48)
def preprocess(img: np.ndarray) -> np.ndarray:
    # Resize to 48x48
    # img = cv2.resize(image, (48, 48))
    # Normalize [0,1]
    img = img.astype(np.float32) / 255.0
    # Change HWC -> CHW
    img = np.transpose(img, (1, 0, 2))
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    return img

def infer(img: np.ndarray, bboxes: np.ndarray) -> np.ndarray:
    num_boxes = bboxes.shape[0]
    tempimg = np.zeros((48, 48, 3, num_boxes), dtype=np.float32)
    # Get temporary image for each bbox
    for i, box in enumerate(bboxes):
        x1, y1, x2, y2, conf = box
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cropped = img[y1:y2, x1:x2]

        tempimg[:, :, :, i] = cv2.resize(cropped, (48, 48))


    tempimg = (tempimg - 127.5) * 0.00784313725
    input_data = np.transpose(tempimg, (3, 1, 0, 2))
    input_data = input_data.astype(np.float32)
    # Load model
    onet = load_model(onnx_model_path)
    # Get current time
    start_time = time()
    # inference

    out = onet(input_data)

    out0 = np.transpose(out[0]) # Box regression shape (4, num_boxes)
    out1 = np.transpose(out[1]) # Landmark regression shape (10, num_boxes)
    out2 = np.transpose(out[2]) # Face classification shape (2, num_boxes)

     # Extract face scores (probability of face class)
    score = out2[1, :]
    print("Scores:", score)
    ipass = np.where(score > 0.3)  # use your O-Net threshold here

    if ipass[0].size == 0:
        return np.empty((0,)), np.empty((0,))

    # Filter boxes and outputs
    total_boxes = np.hstack([
        bboxes[ipass[0], 0:4].copy(),
        np.expand_dims(score[ipass].copy(), 1)
    ])
    points = out1[:, ipass[0]]
    mv = out0[:, ipass[0]]

    # Refine landmarks to absolute coords
    w = total_boxes[:, 2] - total_boxes[:, 0] + 1
    h = total_boxes[:, 3] - total_boxes[:, 1] + 1
    points[0:5, :]  = np.tile(w, (5, 1)) * points[0:5, :]  + np.tile(total_boxes[:, 0], (5, 1)) - 1
    points[5:10, :] = np.tile(h, (5, 1)) * points[5:10, :] + np.tile(total_boxes[:, 1], (5, 1)) - 1
    # end time
    end_time = time()
    # Measure elapsed time
    elapsed_time = end_time - start_time
    print(f"O-Net inference time: {elapsed_time*1000:.2f} ms")

    return total_boxes, points
  

def draw_detections(image: np.ndarray, boxes: np.ndarray, points: np.ndarray,
                    box_color=(0, 255, 0), landmark_color=(0, 0, 255)) -> np.ndarray:
    """
    Draw bounding boxes and landmarks on the image.

    Args:
        image (np.ndarray): Original image.
        boxes (np.ndarray): Detected boxes (N, 5) → [x1, y1, x2, y2, conf].
        points (np.ndarray): Landmarks (10, N).
        box_color (tuple): Color for bounding boxes (BGR).
        landmark_color (tuple): Color for landmarks (BGR).

    Returns:
        np.ndarray: Image with detections drawn.
    """
    output = image.copy()

    for i, box in enumerate(boxes):
        x1, y1, x2, y2, conf = box.astype(int)
        cv2.rectangle(output, (x1, y1), (x2, y2), box_color, 2)

        # Extract landmarks for this face
        landmark = points[:, i].astype(int)

        # Draw 5 facial landmarks
        cv2.circle(output, (landmark[0], landmark[5]), 2, landmark_color, -1)  # left eye
        cv2.circle(output, (landmark[1], landmark[6]), 2, landmark_color, -1)  # right eye
        cv2.circle(output, (landmark[2], landmark[7]), 2, landmark_color, -1)  # nose
        cv2.circle(output, (landmark[3], landmark[8]), 2, landmark_color, -1)  # mouth left
        cv2.circle(output, (landmark[4], landmark[9]), 2, landmark_color, -1)  # mouth right

    return output


# Load an example image (replace 'face.jpg' with your image path)
image = cv2.imread('alutex_test_2.png')




model=YOLO("head_detection.pt")
results=model(image)

#  Get boxes from results
bboxes=results[0].boxes.xyxy.cpu().numpy()
# Convert coordinates to square
widths = bboxes[:, 2] - bboxes[:, 0]
heights = bboxes[:, 3] - bboxes[:, 1]
max_side = np.maximum(widths, heights)
centers_x = (bboxes[:, 0] + bboxes[:, 2]) / 2
centers_y = (bboxes[:, 1] + bboxes[:, 3]) / 2
bboxes[:, 0] = centers_x - max_side / 2
bboxes[:, 1] = centers_y - max_side / 2
bboxes[:, 2] = centers_x + max_side / 2
bboxes[:, 3] = centers_y + max_side / 2
# Ensure coordinates are within image bounds
bboxes[:, 0] = np.clip(bboxes[:, 0], 0, image.shape[1] - 1)
bboxes[:, 1] = np.clip(bboxes[:, 1], 0, image.shape[0] - 1)
bboxes[:, 2] = np.clip(bboxes[:, 2], 0, image.shape[1] - 1)
bboxes[:, 3] = np.clip(bboxes[:, 3], 0, image.shape[0] - 1)
#  Draw boxes on the image


confes =results[0].boxes.conf.cpu().numpy()
# Combine boxes and confidences
bboxes = np.hstack((bboxes, confes.reshape(-1, 1)))
print("YOLO boxes:", bboxes)

# input_data = preprocess(image)
# bbox,confidence
# bboxes = np.array([[ 35.23504876,  42.59786487, 205.87173931, 213.23455542,          0.99283856]])
# Format: [x1, y1, x2, y2, score]
# bboxes = np.array([[151.01941602, 106.47953564, 437.39440571, 352.85452533, 0.99283856]]*50, dtype=np.float32)
print("BBoxes:", bboxes.shape)

boxes, points = infer(image, bboxes)

# Draw boxes + landmarks
result_img = draw_detections(image, boxes, points)
# Show the image with detections
cv2.imshow('O-Net Detections', result_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
# Save the image with detections
