import onnxruntime as ort
import numpy as np
import cv2
from onnx_runner import load_model
from time import time
from ultralytics import YOLO


def harr_cascade_face_detector(image: np.ndarray):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    bboxes = []
    for (x, y, w, h) in faces:
        bboxes.append([x, y, x+w, y+h, 1.0])  # Adding a dummy confidence score of 1.0

    return np.array(bboxes)


def yolo_face_detector(image: np.ndarray):
    model = YOLO("head_detection.pt")  # Load a pre-trained YOLO model for head detection
    results = model(image)
    bboxes = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()
            bboxes.append([x1, y1, x2, y2, conf])
    return np.array(bboxes)


# 1. Load O-Net model
onnx_model_path = "weights/onet.onnx"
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

def bbreg(boundingbox, reg):
    # calibrate bounding boxes
    if reg.shape[1] == 1:
        reg = np.reshape(reg, (reg.shape[2], reg.shape[3]))

    w = boundingbox[:, 2] - boundingbox[:, 0] + 1
    h = boundingbox[:, 3] - boundingbox[:, 1] + 1
    b1 = boundingbox[:, 0] + reg[:, 0] * w
    b2 = boundingbox[:, 1] + reg[:, 1] * h
    b3 = boundingbox[:, 2] + reg[:, 2] * w
    b4 = boundingbox[:, 3] + reg[:, 3] * h
    boundingbox[:, 0:4] = np.transpose(np.vstack([b1, b2, b3, b4]))
    return boundingbox
def rnet_infer(img: np.ndarray, bboxes: np.ndarray, onnx_model_path: str = "weights/rnet.onnx") -> np.ndarray:
    """
    Run R-Net inference on candidate boxes from P-Net or another detector.
    
    Args:
        img (np.ndarray): Original image.
        bboxes (np.ndarray): Candidate bounding boxes [N, 5] → [x1, y1, x2, y2, conf].
        onnx_model_path (str): Path to R-Net ONNX model.
    
    Returns:
        np.ndarray: Refined bounding boxes [M, 5] after R-Net filtering.
    """
    num_boxes = bboxes.shape[0]
    if num_boxes == 0:
        return np.empty((0, 5))

    # Prepare cropped regions (24x24)
    tempimg = np.zeros((24, 24, 3, num_boxes), dtype=np.float32)
    for i, box in enumerate(bboxes):
        x1, y1, x2, y2, conf = box
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cropped = img[y1:y2, x1:x2]

        if cropped.size == 0:
            continue

        tempimg[:, :, :, i] = cv2.resize(cropped, (24, 24))

    # Normalize
    tempimg = (tempimg - 127.5) * 0.0078125
    input_data = np.transpose(tempimg, (3, 1, 0, 2))  # NCHW
    input_data = input_data.astype(np.float32)

    # Load R-Net
    rnet = load_model(onnx_model_path)
    # Start time
    start_time = time()
    # Inference
    out = rnet(input_data)
    out0 = np.transpose(out[0])  # bounding box regression
    out1 = np.transpose(out[1])  # classification scores
    

    score = out1[1, :]  # face probabilities
    print("R-Net Scores:", score)
    ipass = np.where(score > 0)  # threshold for R-Net

    if ipass[0].size == 0:
        return np.empty((0, 5))

    # Keep only passed boxes
    total_boxes = np.hstack([
        bboxes[ipass[0], 0:4].copy(),
        np.expand_dims(score[ipass].copy(), 1)
    ])

    mv = out0[:, ipass[0]]
    total_boxes = bbreg(total_boxes.copy(), mv.T)
    # End time
    end_time = time()
    # Measure elapsed time
    elapsed_time = end_time - start_time
    print(f"R-Net inference time: {elapsed_time*1000:.2f} ms")
    return total_boxes

def onet_infer(img: np.ndarray, bboxes: np.ndarray) -> np.ndarray:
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
    ipass = np.where(score > 0)  # use your O-Net threshold here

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
    # Calibrate bounding boxes
    total_boxes = bbreg(total_boxes, mv.T)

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
        if len(points) == 0:
            continue
        # Extract landmarks for this face
        landmark = points[:, i].astype(int)
     

        # Draw 5 facial landmarks
        cv2.circle(output, (landmark[0], landmark[5]), 2, landmark_color, -1)  # left eye
        cv2.circle(output, (landmark[1], landmark[6]), 2, landmark_color, -1)  # right eye
        cv2.circle(output, (landmark[2], landmark[7]), 2, landmark_color, -1)  # nose
        cv2.circle(output, (landmark[3], landmark[8]), 2, landmark_color, -1)  # mouth left
        cv2.circle(output, (landmark[4], landmark[9]), 2, landmark_color, -1)  # mouth right

    return output

def crop_face_with_padding(image: np.ndarray, boxes: np.ndarray, padding: int = 300) -> np.ndarray:
    """
    Crop the first detected face with padding.
    
    Args:
        image (np.ndarray): Original image.
        boxes (np.ndarray): Detected bounding boxes, shape (N, 5) where each row = [x1, y1, x2, y2, conf].
        padding (int): Extra pixels to pad around the face.

    Returns:
        np.ndarray: Cropped face region (with padding). If no face detected, returns original image.
    """
    if boxes.shape[0] > 0:
        x1, y1, x2, y2, conf = boxes[0].astype(int)

        # Apply padding safely within image boundaries
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(image.shape[1], x2 + padding)
        y2 = min(image.shape[0], y2 + padding)

        return image[y1:y2, x1:x2]
    else:
        return image

# 3. Load an image
image_path = "alutex_test_1.png"
image = cv2.imread(image_path)




# Detect faces using YOLO
bboxes = yolo_face_detector(image)
head_image = draw_detections(image, bboxes, [])
cv2.imshow("Head Detections", head_image)
# Get start time of R-Net
start_time = time()
# Run R-Net to refine boxes
bboxes = rnet_infer(image, bboxes)
# Run O-Net to get final boxes and landmarks
boxes, points = onet_infer(image, bboxes)
print("Refined boxes after R-Net:", bboxes)
# Get end time of R-Net

end_time = time()
# Measure elapsed time
elapsed_time = end_time - start_time
print(f"Landmark processing time: {elapsed_time*1000:.2f} ms")


# 6. Draw detections
output_image = draw_detections(image, boxes, points)

# face_crop = crop_face_with_padding(output_image, boxes, padding=300)


cv2.imshow("YOLO Detections", output_image)
cv2.waitKey(0)

cv2.destroyAllWindows()
