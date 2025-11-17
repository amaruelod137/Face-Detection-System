import torch
import torch.nn.functional as F
from torchvision import transforms
import sys
from PIL import Image
from net import Net


# predicting method
def predict_image(image_path):
    """Predict the class of an image using a trained model.

    Args:
        image_path (str): The path to the image file.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # process the image
    transform = transforms.Compose(
        [
            transforms.Grayscale(),
            transforms.Resize((36, 36)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    image = Image.open(image_path).convert("L")
    image = (
        transform(image).unsqueeze(0).to(device)
    )  # add batch dimension [1, 1, 36, 36]

    model = Net().to(device)
    model.load_state_dict(torch.load("model.pth"))

    model.eval()

    with torch.no_grad():
        outputs = model(image)
        probabilities = F.softmax(outputs, dim=1)
        pred_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0, pred_class].item()
    class_name = ["noface", "face"]
    print(f"Predicted class: {class_name[pred_class]}, Confidence: {confidence:.2f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python predict.py image_path/image.pgm")
    else:
        image_path = sys.argv[1]
        predict_image(image_path)
