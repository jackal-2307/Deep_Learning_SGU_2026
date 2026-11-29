import argparse
import time
from pathlib import Path

import numpy as np

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from pytorch_models import MLP, CNN, CnnLSTM, GaussianMLP, VehicleDetector

REPORT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPORT_ROOT.parent
DATA_ROOT = WORKSPACE_ROOT / "PyTorch" / "data"
if not DATA_ROOT.exists():
    DATA_ROOT = WORKSPACE_ROOT / "datasets"
if not DATA_ROOT.exists():
    DATA_ROOT = REPORT_ROOT / "data"


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.bad_epochs = 0
        self.stop = False

    def step(self, loss):
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                self.stop = True


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    count = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        if targets.ndim == 1 and outputs.shape[1] == 1:
            targets = targets.view(-1, 1)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
        if outputs.shape[1] > 1:
            correct += (outputs.argmax(1) == targets).sum().item()
        count += inputs.size(0)
    accuracy = correct / count if count else 0.0
    return total_loss / count, accuracy


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        if targets.ndim == 1 and outputs.shape[1] == 1:
            targets = targets.view(-1, 1)
        loss = criterion(outputs, targets)
        total_loss += loss.item() * inputs.size(0)
        if outputs.shape[1] > 1:
            correct += (outputs.argmax(1) == targets).sum().item()
        count += inputs.size(0)
    accuracy = correct / count if count else 0.0
    return total_loss / count, accuracy


def mnist_loaders(batch_size):
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    train_data = datasets.MNIST(str(DATA_ROOT), train=True, download=True, transform=transform)
    test_data = datasets.MNIST(str(DATA_ROOT), train=False, download=True, transform=transform)
    return (
        DataLoader(train_data, batch_size=batch_size, shuffle=True),
        DataLoader(test_data, batch_size=batch_size),
    )


def mnist_sequence_loader(batch_size, limit=None, seed=2018):
    transform = transforms.Compose([transforms.ToTensor()])
    train_data = datasets.MNIST(str(DATA_ROOT), train=True, download=False, transform=transform)
    test_data = datasets.MNIST(str(DATA_ROOT), train=False, download=False, transform=transform)
    rng = np.random.default_rng(seed)

    def build(dataset, split_limit):
        count = len(dataset) if split_limit is None else split_limit
        indices = rng.choice(len(dataset), count, replace=False)
        sequences = torch.zeros((count, 8, 28, 28, 1), dtype=torch.float32)
        targets = torch.zeros(count, dtype=torch.float32)
        for index, source_index in enumerate(indices):
            image, label = dataset[int(source_index)]
            number = int(rng.integers(1, 9))
            selected = rng.choice(len(dataset), number, replace=False)
            sum_value = 0
            for position, selected_index in enumerate(selected):
                selected_image, selected_label = dataset[int(selected_index)]
                sequences[index, position, :, :, 0] = selected_image.squeeze(0)
                sum_value += int(selected_label)
            targets[index] = sum_value
        return TensorDataset(sequences, targets)

    train_set = build(train_data, limit)
    test_set = build(test_data, 2000 if limit else 10000)
    return DataLoader(train_set, batch_size=batch_size, shuffle=True), DataLoader(test_set, batch_size=batch_size)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)

    if args.task in ("mnist_mlp", "mnist_cnn"):
        train_loader, test_loader = mnist_loaders(args.batch_size)
        model = MLP() if args.task == "mnist_mlp" else CNN()
        criterion = nn.CrossEntropyLoss()
    elif args.task == "vehicle":
        from PIL import Image
        import numpy as np
        root = DATA_ROOT / "car_data" / "data" / "obj_detection"
        cars = list((root / "vehicles").glob("*/*.png"))
        non_cars = list((root / "non-vehicles").glob("*/*.png"))
        images = []
        labels = []
        for path in cars:
            images.append(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32))
            labels.append(1.0)
        for path in non_cars:
            images.append(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32))
            labels.append(-1.0)
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
        y = torch.tensor(labels, dtype=torch.float32).view(-1, 1)
        split = int(len(y) * 0.7)
        indices = torch.randperm(len(y))
        train_loader = DataLoader(TensorDataset(x[indices[:split]], y[indices[:split]]), batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(TensorDataset(x[indices[split:]], y[indices[split:]]), batch_size=args.batch_size)
        model = VehicleDetector()
        criterion = nn.MSELoss()
    elif args.task == "mnist_cnn_lstm":
        train_loader, test_loader = mnist_sequence_loader(args.batch_size, limit=4000)
        model = CnnLSTM(max_steps=8)
        criterion = nn.L1Loss()
    else:
        raise argparse.ArgumentError(None, "Unsupported task")

    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_accuracy = 0.0
    start = time.time()
    for epoch in range(args.epochs):
        train_loss, train_accuracy = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            torch.save(model.state_dict(), output_path)
        print(
            f"Epoch {epoch + 1:03d}/{args.epochs}: "
            f"train_loss={train_loss:.4f}, train_acc={train_accuracy:.4f}, "
            f"test_loss={test_loss:.4f}, test_acc={test_accuracy:.4f}"
        )
    print(f"Training time: {(time.time() - start) / 60:.2f} minutes")
    print(f"Best test accuracy: {best_accuracy:.4f}")
    print(f"Saved model: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PyTorch conversion of the course examples")
    parser.add_argument("--task", choices=["mnist_mlp", "mnist_cnn", "vehicle", "mnist_cnn_lstm"], default="mnist_cnn")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=2018)
    parser.add_argument("--output", default=str(REPORT_ROOT / "checkpoints" / "best_model.pt"))
    parser.add_argument("--cpu", action="store_true")
    train(parser.parse_args())
