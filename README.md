# Tesla Object Detection using YOLOv8n and Streamlit

A Python computer-vision project that detects objects in uploaded images using YOLOv8 Nano and displays bounding boxes, class names, confidence scores, object counts, and a downloadable annotated image.

## Important: generic car detection vs Tesla recognition

The standard `yolov8n.pt` model is pretrained on the COCO dataset. It can detect the general `car` class, but it does **not** reliably identify a car as a Tesla or distinguish Tesla Model 3/S/X/Y.

For Tesla-specific predictions, train the model using a custom, correctly annotated Tesla dataset. After training, the app automatically loads `models/best.pt` if that file exists. The example dataset YAML defines four Tesla model classes; change the class list to match your actual dataset labels.

## Features

- Image upload (JPG, JPEG, PNG, BMP, WEBP)
- YOLOv8n object detection
- Bounding-box visualization
- Confidence threshold control
- Detection count and result table
- Download annotated prediction image
- Custom Tesla model training script

## 1. Requirements

- Windows 10/11, macOS, or Linux
- Python 3.10 or 3.11 recommended
- Internet connection for first-time package/model downloads
- At least 8 GB RAM recommended for comfortable CPU use
- A GPU is optional; CPU training is slower

> If you use a newer Python version and a dependency fails to install, create the environment with Python 3.10 or 3.11.


## 2. Create and activate a virtual environment (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```bat
py -3.11 -m venv .venv
.venv\\Scripts\\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Run the Streamlit application

```powershell
streamlit run app.py
```

Streamlit opens a local browser page. Upload an image to see predictions.

- If `models/best.pt` exists, the app uses your Tesla-trained model.
- If it does not exist, the app downloads/uses `yolov8n.pt` and detects general COCO objects. A result labelled `car` is not proof that the vehicle is a Tesla.

## 5. Prepare a Tesla dataset

Use a dataset you have permission to use. Each image must have a matching YOLO-format text label file with the same base filename.

Example:

```text
dataset/
  data.yaml
  images/
    train/
      tesla_001.jpg
      tesla_002.jpg
    val/
      tesla_101.jpg
  labels/
    train/
      tesla_001.txt
      tesla_002.txt
    val/
      tesla_101.txt
```

Each row in a label file uses:

```text
class_id x_center y_center width height
```

Coordinates must be normalized from 0 to 1. Example:

```text
0 0.512 0.488 0.620 0.410
```

Draw a bounding box around each Tesla vehicle and assign the correct class ID. Ensure train and validation images are separate and include varied viewpoints, lighting, backgrounds, distances, and occlusions. Do not label non-Tesla vehicles as Tesla.

The supplied `dataset/data.yaml` uses:
- 0 = tesla_model_3
- 1 = tesla_model_s
- 2 = tesla_model_x
- 3 = tesla_model_y

If you only have labels for Tesla/not-Tesla, change `names` to a single class, for example `0: tesla`, and label only Tesla objects as class 0. A detector trained only on Tesla-positive images may not learn robust rejection of other car makes; include representative negative/non-Tesla examples in the dataset and follow the labelling strategy supported by your annotation workflow.

## 6. Train the custom YOLOv8n model

After adding images and label files:

```powershell
python train.py --data dataset/data.yaml --epochs 80 --imgsz 640 --batch 8
```

For a low-memory computer, reduce the batch size:

```powershell
python train.py --epochs 50 --batch 2
```

For CPU-only training:

```powershell
python train.py --device cpu --epochs 50 --batch 2
```

The training script starts from the pretrained YOLOv8 Nano weights and fine-tunes them on your dataset. When training succeeds, it copies the best checkpoint to:

```text
models/best.pt
```

Restart Streamlit after training so the app loads the custom weights.

## 7. Run image prediction from terminal

```powershell
python detect.py --source path/to/tesla_photo.jpg --weights models/best.pt --conf 0.35
```

Predicted images are saved under `outputs/prediction/`.

## 8. Evaluate the model

Ultralytics reports precision, recall, mAP50, and mAP50-95 during validation/training. Review the generated results and confusion matrix in the `runs/tesla/` output folder.

- Precision: of predicted Tesla detections, how many are correct?
- Recall: of actual Tesla objects, how many were detected?
- mAP50: mean average precision at IoU 0.50.
- mAP50-95: mean average precision averaged over IoU thresholds 0.50 to 0.95.

Do not report an accuracy percentage unless you calculate it using a clearly defined evaluation method and a held-out test set. Object detection is normally evaluated with precision, recall, and mAP rather than simple classification accuracy.

## 9. Troubleshooting

**`streamlit` is not recognized**
```powershell
python -m streamlit run app.py
```

**`No module named ultralytics`**
```powershell
python -m pip install -r requirements.txt
```

**`models/best.pt` missing**
Train the custom model first. The app can still run with generic YOLOv8n COCO weights, but it cannot confirm Tesla brand identity.

**Out of memory**
Use `--batch 2`, reduce image size to `--imgsz 416`, or use CPU (slower).

## Project files

- `app.py` - Streamlit image-upload interface and predictions
- `train.py` - custom YOLOv8n training
- `dataset/data.yaml` - dataset paths and class names
- `requirements.txt` - Python dependencies
