import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from pytorch_models import SegNet, VehicleDetector
from train import EarlyStopping

REPORT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPORT_ROOT.parent
DATA_ROOT = WORKSPACE_ROOT / "PyTorch" / "data"
if not DATA_ROOT.exists():
    DATA_ROOT = WORKSPACE_ROOT / "datasets"
if not DATA_ROOT.exists():
    DATA_ROOT = REPORT_ROOT / "data"


class SegNetDataset(Dataset):
    CLASS_COLORS = (255, 43, 85, 128, 170, 212, 0)

    def __init__(self, split, root=None):
        root = Path(root) if root else DATA_ROOT / "depth_hand" / "data" / "segnet"
        base = Path(root) / split
        self.depth_files = sorted((base / "depth").glob("*.png"))

    def __len__(self):
        return len(self.depth_files)

    def __getitem__(self, index):
        depth_path = self.depth_files[index]
        label_name = depth_path.name.replace("_depth_", "_labels_")
        label_path = depth_path.parent.parent / "labels" / label_name
        depth = TF.resize(Image.open(depth_path).convert("L"), (96, 96), interpolation=TF.InterpolationMode.BILINEAR)
        label = TF.resize(Image.open(label_path).convert("L"), (96, 96), interpolation=TF.InterpolationMode.NEAREST)

        depth_array = np.asarray(depth, dtype=np.float32) / 255.0
        label_array = np.asarray(label)
        target = np.zeros((7, 96, 96), dtype=np.float32)
        for class_index, color in enumerate(self.CLASS_COLORS):
            target[class_index] = label_array == color
        return torch.from_numpy(depth_array).unsqueeze(0), torch.from_numpy(target)


class VehicleDataset(Dataset):
    def __init__(self, root=None):
        root = Path(root) if root else DATA_ROOT / "car_data" / "data" / "obj_detection"
        cars = list((root / "vehicles").glob("*/*.png"))
        non_cars = list((root / "non-vehicles").glob("*/*.png"))
        self.files = [(path, 1.0) for path in cars] + [(path, -1.0) for path in non_cars]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path, label = self.files[index]
        image = TF.resize(Image.open(path).convert("RGB"), (64, 64), interpolation=TF.InterpolationMode.BILINEAR)
        tensor = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1)
        return tensor, torch.tensor([label], dtype=torch.float32)


def segment(root, epochs, batch_size, device_name):
    device = torch.device("cuda" if torch.cuda.is_available() and device_name != "cpu" else "cpu")
    train_loader = DataLoader(SegNetDataset("train", root), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(SegNetDataset("test", root), batch_size=batch_size)
    model = SegNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    stopper = EarlyStopping(patience=5)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for depth, target in train_loader:
            depth, target = depth.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(depth)
            loss = criterion(output, target.argmax(dim=1))
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * depth.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        test_loss = 0.0
        correct = 0
        pixels = 0
        with torch.no_grad():
            for depth, target in test_loader:
                depth, target = depth.to(device), target.to(device)
                output = model(depth)
                test_loss += criterion(output, target.argmax(dim=1)).item() * depth.size(0)
                prediction = output.argmax(dim=1)
                correct += (prediction == target.argmax(dim=1)).sum().item()
                pixels += prediction.numel()
        test_loss /= len(test_loader.dataset)
        print(f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, test_loss={test_loss:.4f}, pixel_acc={correct / pixels:.4f}")
        stopper.step(test_loss)
        if stopper.stop:
            print("Early stopping triggered")
            break
        checkpoint = REPORT_ROOT / "checkpoints" / "segnet_best.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint)


def vehicle(root, epochs, batch_size, device_name):
    device = torch.device("cuda" if torch.cuda.is_available() and device_name != "cpu" else "cpu")
    dataset = VehicleDataset(root)
    split = int(len(dataset) * 0.7)
    train_set, test_set = torch.utils.data.random_split(dataset, [split, len(dataset) - split])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size)
    model = VehicleDetector().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    stopper = EarlyStopping(patience=5)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for image, target in train_loader:
            image, target = image.to(device), target.to(device)
            optimizer.zero_grad()
            loss = criterion(model(image), target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * image.size(0)

        model.eval()
        test_loss = 0.0
        correct = 0
        with torch.no_grad():
            for image, target in test_loader:
                image, target = image.to(device), target.to(device)
                output = model(image)
                test_loss += criterion(output, target).item() * image.size(0)
                correct += ((output > 0) == (target > 0)).sum().item()
        test_loss /= len(test_loader.dataset)
        accuracy = correct / len(test_loader.dataset)
        print(f"Epoch {epoch + 1}: train_loss={train_loss / len(train_loader.dataset):.4f}, test_loss={test_loss:.4f}, acc={accuracy:.4f}")
        stopper.step(test_loss)
        if stopper.stop:
            print("Early stopping triggered")
            break
        checkpoint = REPORT_ROOT / "checkpoints" / "vehicle_best.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["segnet", "vehicle"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--root")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.task == "segnet":
        segment(args.root, args.epochs, args.batch_size, "cpu" if args.cpu else "cuda")
    else:
        vehicle(args.root, args.epochs, args.batch_size, "cpu" if args.cpu else "cuda")
