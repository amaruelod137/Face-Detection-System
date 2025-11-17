import torch
from sklearn.metrics import precision_score
from net import Net
import os
from load_data import load_data


def test():
    """Test the trained model on the test dataset."""
    # set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Net().to(device)
    if os.path.exists("model.pth"):
        model.load_state_dict(torch.load("model.pth"))
        print("Loaded model from model.pth")

    _, _, test_loader = load_data()

    model.eval()
    test_correct, test_total = 0, 0
    all_predicted, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, dim=1)

            all_predicted.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            test_correct += (predicted == labels).sum().item()
            test_total += labels.size(0)

    test_acc = test_correct / test_total if test_total > 0 else 0.0
    test_precision = precision_score(all_labels, all_predicted, average="binary")

    print(f"Test Accuracy: {test_acc:.2f}")
    print(f"Test Precision: {test_precision:.2f}")


if __name__ == "__main__":
    test()
