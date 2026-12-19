# Pre-trained Deep Learning & Computer Vision Models

A collection of applied computer vision and driver-safety monitoring experiments implemented with **PyTorch**, **TensorFlow/Keras**, **YOLOv3 / YOLOv4 / YOLOv5**, **ResNet-50**, **OpenCV**, and **DeepFace**.

---

## Repository Modules

| Folder | Task / Focus | Key Notebooks & Scripts |
|---|---|---|
| [`DrowsyDetectNet/`](./DrowsyDetectNet) | Driver state classification (`Focused`, `Sleepy`, `Yawning`, `Distracted`, `Angry`) using **YOLOv5 + ResNet-50 + LSTM** | `YOLOv5_+ResNet+LSTm(DrowsyDetectNet).ipynb`, `yolov5_+resnet+lstm(DrowsyDetectNet).py` |
| [`Driver Attentiveness Detection/`](./Driver%20Attentiveness%20Detection) | Driver attentiveness detection pipelines | Experiment modules |
| [`distracted Focused with confidence score/`](./distracted%20Focused%20with%20confidence%20score) | Sequence dataset preparation, feature extraction, PyTorch training & inference with confidence scores | `create_dataset.py`, `feature_extractor.py`, `prepare_sequences.py`, `model.py`, `infer.py` |
| [`focused or not fused while driving car/`](./focused%20or%20not%20fused%20while%20driving%20car) | Driver focus vs. distraction classification | `focused_or_not_fused_while_driving_car.ipynb`, `.py` |
| [`eye close & open/`](./eye%20close%20%26%20open) | Eye-state (open/closed) classifier (`Keras`) | `eye__open_close_model.ipynb`, `eye__open_close_model.py`, `keras_model.h5` |
| [`Gaze_estimation/`](./Gaze_estimation) | Real-time gaze direction estimation | `Gaze_estimation.ipynb`, `gaze_estimation.py` |
| [`Emotion_Detection/`](./Emotion_Detection) & [`Fer2013_model_pre-train/`](./Fer2013_model_pre-train) | Facial emotion recognition (`PyTorch` & `FER-2013` Keras baseline) | `best_emotion_model.pth`, `Fer2013_dataset_model.ipynb`, `.py` |
| [`Deepface/`](./Deepface) | Face recognition & attribute pipeline experiments | `Deepface.ipynb`, `Deepface.py` |
| [`Image classification/`](./Image%20classification) | Transfer-learning classification using pre-trained **ResNet** | `resnet_pre_train/` |
| [`Multi-class object detector using boundary box/`](./Multi-class%20object%20detector%20using%20boundary%20box) | Bounding-box multi-class detection using **YOLOv3 & YOLOv4** | `Yolov3  & Yolov4...` |

---

## Tech Stack

- **Frameworks:** PyTorch, TensorFlow / Keras, `torchvision`
- **Vision & Detection:** YOLO (v3/v4/v5), ResNet-50, DeepFace, OpenCV
- **Language:** Python 3, Jupyter Notebook
