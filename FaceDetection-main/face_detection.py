import torch
from torchvision import transforms
import torch.nn.functional as F
import cv2
import argparse
from net import Net


def image_pyramid(image, scale=1.2, min_size=(36, 36)):
    """Generate an image pyramid.

    Args:
        image (numpy.ndarray): The input image.
        scale (float): The scale factor for each layer in the pyramid. Greater than 1.
        min_size (tuple): The minimum (width, height) for the smallest layer in the pyramid.

    Returns:
        numpy.ndarray: The next resized image layer in the pyramid.
    """
    yield image

    while True:
        w = int(image.shape[1] / scale)
        h = int(image.shape[0] / scale)
        image = cv2.resize(image, (w, h))
        if w < min_size[0] or h < min_size[1]:
            break
        yield image


def sliding_window(image, step_size, window_size):
    """Generate a sliding window.

    Args:
        image (numpy.ndarray): The input image.
        step_size (int): The step size for the sliding window.
        window_size (tuple): The (width, height) of the sliding window.

    Returns:
        tuple: The (x, y, window) coordinates of the sliding window.
    """
    for y in range(0, image.shape[0] - window_size[1], step_size):
        for x in range(0, image.shape[1] - window_size[0], step_size):
            window = image[y : y + window_size[1], x : x + window_size[0]]
            yield (x, y, window)


def detect(
    image, model, device="cpu", step_size=18, window_size=(36, 36), threshold=0.9
):
    """Detect faces from the image.

    Args:
        image (numpy.ndarray): The input image.
        model (torch.nn.Module): The trained PyTorch model.
        device (str, optional): The device to use for inference. Defaults to 'cpu'.
        step_size (int, optional): The step size for the sliding window. Defaults to 18.
        window_size (tuple, optional): The size of the sliding window. Defaults to (36, 36).
        threshold (float, optional): The threshold for face detection. Defaults to 0.8.

    Returns:
        list of dicts: A list of bounding boxes for detected faces:
            - 'box': (x1, y1, x2, y2)
            - 'score': float, confidence score
    """
    model.eval()
    results = []
    orig_h, orig_w = image.shape[:2]

    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Grayscale(),
            transforms.Resize(window_size),
            transforms.ToTensor(),
        ]
    )
    for resized in image_pyramid(image):
        scale_x = orig_w / float(resized.shape[1])
        scale_y = orig_h / float(resized.shape[0])

        for x, y, window in sliding_window(resized, step_size, window_size):
            if window.shape[0] != window_size[1] or window.shape[1] != window_size[0]:
                continue
            tensor = transform(window).unsqueeze(0).to(device)
            with torch.no_grad():
                output = model(tensor)
                probs = F.softmax(output, dim=1)
                score = probs[0, 1].item()

            if score >= threshold:
                x1 = int(x * scale_x)
                y1 = int(y * scale_y)
                x2 = int((x + window_size[0]) * scale_x)
                y2 = int((y + window_size[1]) * scale_y)
                results.append({"box": (x1, y1, x2, y2), "score": score})
    return results


def non_max_suppression(boxes, threshold=0.3):
    """Apply non-maximum suppression to the results.

    Args:
        boxes (list): A list of dictionaries, each containing a box and a score.
        threshold (float): The threshold for IoU.

    Returns:
        list: A list of dictionaries, each containing a box and a score after nms.
    """
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda x: x["score"], reverse=True)
    picked = []

    while boxes:
        best = boxes.pop(0)
        picked.append(best)
        keep = []
        for box in boxes:
            iou = compute_iou(best["box"], box["box"])
            if iou < threshold:
                keep.append(box)
        boxes = keep
    return picked


def compute_iou(boxA, boxB):
    """Compute the Intersection over Union (IoU) of two boxes.

    Args:
        boxA (list): A list of four integers [x1, y1, x2, y2].
        boxB (list): A list of four integers [x1, y1, x2, y2].

    Returns:
        float: The IoU of the two boxes.
    """
    x1 = max(boxA[0], boxB[0])
    y1 = max(boxA[1], boxB[1])
    x2 = min(boxA[2], boxB[2])
    y2 = min(boxA[3], boxB[3])

    interArea = max(0, x2 - x1 + 1) * max(0, y2 - y1 + 1)
    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou


def draw_boxes(image, boxes, color=(0, 255, 0)):
    """Draw boxes on the image.

    Args:
        image (numpy.ndarray): The image to draw on.
        boxes (list): A list of boxes, each box is a list of four integers [x1, y1, x2, y2].
        color (tuple, optional): The color of the boxes. Defaults to (0, 255, 0).

    Returns:
        numpy.ndarray: The image with boxes drawn on it.
    """
    for entry in boxes:
        (x1, y1, x2, y2) = entry["box"]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"{entry['score']:.2f}"
        cv2.putText(image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return image


def face_detection(image_path):
    """Detect faces from the image.

    Args:
        image_path (str): The path to the input image.

    Returns:
        numpy.ndarray: The image with boxes drawn on it.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Net().to(device)
    model.load_state_dict(torch.load("model.pth"))
    model.eval()

    img = cv2.imread(image_path)

    detections = detect(img, model, device)
    filtered_boxes = non_max_suppression(detections)

    img_with_boxes = draw_boxes(img.copy(), filtered_boxes)

    return img_with_boxes


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Face Detection")
    parser.add_argument("image_path", type=str, help="Path to the input image")
    args = parser.parse_args()

    img_with_boxes = face_detection(args.image_path)

    # save the result
    cv2.imwrite(f"{args.image_path.split('.')[0]}_result.jpg", img_with_boxes)
    print(f"Result saved to {args.image_path.split('.')[0]}_result.jpg")
