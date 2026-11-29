import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from pytorch_models import VehicleDetector

REPORT_ROOT = Path(__file__).resolve().parents[1]


def locate(checkpoint, image_path, output_path, threshold=0.99, stride=8):
    model = VehicleDetector()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()

    with Image.open(image_path).convert("RGB") as source:
        image = source.copy()
    draw = ImageDraw.Draw(image)
    heatmap = np.zeros((image.height, image.width), dtype=np.float32)

    with torch.no_grad():
        for top in range(0, image.height - 63, stride):
            for left in range(0, image.width - 63, stride):
                patch = image.crop((left, top, left + 64, top + 64))
                tensor = torch.from_numpy(np.asarray(patch, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0)
                score = model(tensor).item()
                heatmap[top:top + 64, left:left + 64] = np.maximum(
                    heatmap[top:top + 64, left:left + 64], score
                )

    detected = np.where(heatmap > threshold)
    boxes = set()
    for top, left in zip(*detected):
        box_left = max(0, left - (left % stride))
        box_top = max(0, top - (top % stride))
        boxes.add((box_left, box_top))
    for left, top in boxes:
        draw.rectangle((left, top, left + 64, top + 64), outline=(0, 255, 0), width=2)

    image.save(output_path)
    print(f"Saved vehicle heatmap visualization: {output_path}")
    print(f"Score range: {heatmap.min():.4f} to {heatmap.max():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(REPORT_ROOT / "checkpoints" / "vehicle_best.pt"))
    parser.add_argument("--image", default=str(REPORT_ROOT / "figures" / "vehicle_test_input.jpg"))
    parser.add_argument("--output", default=str(REPORT_ROOT / "figures" / "vehicle_heatmap.jpg"))
    parser.add_argument("--threshold", type=float, default=0.99)
    parser.add_argument("--stride", type=int, default=8)
    args = parser.parse_args()
    locate(args.checkpoint, args.image, args.output, args.threshold, args.stride)
