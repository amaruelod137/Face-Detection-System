import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import precision_score
from net import Net
import os
from datetime import datetime
from load_data import load_data


def train():
    """Train the model on the training dataset."""
    # set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load data
    train_loader, val_loader, _ = load_data()

    # define the model, loss, and optimizer
    model = Net().to(device)
    if os.path.exists("model.pth"):
        model.load_state_dict(torch.load("model.pth"))
        print("Loaded model from model.pth")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # set up tensorboard
    log_dir = f"runs/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(log_dir=log_dir)
    dummy_input = torch.randn(1, 1, 36, 36).to(device)
    writer.add_graph(model, dummy_input)
    print(
        "run tensorboard to visualize the training process: tensorboard --logdir runs"
    )
    epoch = 15
    # train the model
    for epoch in range(epoch):
        print(f"Epoch [{epoch+1}/{epoch}]")
        model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        avg_loss = running_loss / len(train_loader)
        acc = correct / total
        writer.add_scalar("Loss/train", avg_loss, epoch)
        writer.add_scalar("Accuracy/train", acc, epoch)

        print(f"Epoch [{epoch+1}/{epoch}], Loss: {avg_loss:.4f}, Accuracy: {acc:.2f}")

        # save model checkpoint
        torch.save(model.state_dict(), "model.pth")
        print("Model saved to model.pth")

        # evaluate on validation set
        val_acc, val_precision = evaluate(model, val_loader, device)
        writer.add_scalar("Accuracy/val", val_acc, epoch)
        writer.add_scalar("Precision/val", val_precision, epoch)

    print("[DONE] Training complete")
    writer.close()


def evaluate(model, val_loader, device):
    """Evaluate the model on the validation dataset.

    Args:
        model (torch.nn.Module): The trained PyTorch model.
        val_loader (torch.utils.data.DataLoader): The DataLoader for the validation dataset.
        device (torch.device): The device to use for inference.

    Returns:
        tuple: A tuple containing the validation accuracy and precision.
    """
    model.eval()
    val_correct, val_total = 0, 0
    all_predicted, all_labels = [], []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, dim=1)

            val_correct += (predicted == labels).sum().item()
            val_total += labels.size(0)

            all_predicted.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_acc = val_correct / val_total if val_total > 0 else 0.0
    val_precision = precision_score(all_labels, all_predicted, average="binary")

    print(f"Evaluate Accuracy: {val_acc:.2f}")
    print(f"Precision: {val_precision:.2f}")

    return val_acc, val_precision


if __name__ == "__main__":
    train()
