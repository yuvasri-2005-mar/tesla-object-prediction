from pathlib import Path
import argparse
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8n on a custom Tesla dataset.")
    parser.add_argument("--data", default="dataset/data.yaml", help="Path to dataset YAML")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="", help="Examples: 0 for CUDA GPU, cpu for CPU")
    args = parser.parse_args()

    data_file = Path(args.data)
    if not data_file.exists():
        raise FileNotFoundError(
            f"{data_file} not found. Create dataset/data.yaml and add annotated images/labels first."
        )

    model = YOLO("yolov8n.pt")  # COCO-pretrained YOLOv8 Nano; fine-tune on Tesla-labelled data.
    train_args = {
        "data": str(data_file),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": "runs/tesla",
        "name": "yolov8n_tesla",
        "patience": 20,
        "save": True,
        "plots": True,
    }
    if args.device.strip():
        train_args["device"] = args.device.strip()

    model.train(**train_args)

    # Ultralytics normally saves best.pt here.
    best = Path("runs/tesla/yolov8n_tesla/weights/best.pt")
    if best.exists():
        destination = Path("models/best.pt")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(best.read_bytes())
        print(f"Best model copied to: {destination}")
    else:
        print("Training finished, but best.pt was not found at the expected location.")
        print("Check the run folder printed by Ultralytics.")

if __name__ == "__main__":
    main()
