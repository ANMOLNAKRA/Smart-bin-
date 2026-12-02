#  Plastic Waste Classification Using Deep Learning

A deep learning-based waste classification system that identifies different categories of waste from images using **Transfer Learning with MobileNetV2**. The system classifies waste into six categories and can distinguish plastic waste from other waste materials for intelligent waste segregation.

---

##  Project Overview

Effective waste segregation is an important step toward sustainable waste management and recycling. Manual waste classification can be time-consuming and prone to human error.

This project implements a computer vision-based waste classification system using a Convolutional Neural Network (CNN) with MobileNetV2 as its pretrained backbone.

The model analyzes input waste images and predicts one of six waste categories:

1. Biodegradable
2. Cardboard
3. Metal
4. Other Waste
5. Paper
6. Plastic

The primary objective is to identify plastic waste separately from other categories, enabling a potential automated waste segregation workflow.

##  Objectives

- Develop an image-based waste classification model using deep learning.
- Apply transfer learning to leverage pretrained ImageNet features.
- Improve classification performance through a two-stage training strategy.
- Evaluate the model using accuracy, precision, recall, F1-score, and confusion matrices.
- Enable plastic-versus-other-waste identification through the six-class classification output.

##  Model Architecture

The project uses **MobileNetV2**, a lightweight CNN architecture pretrained on ImageNet.

MobileNetV2 is selected because of its computational efficiency and ability to extract meaningful visual features while maintaining relatively low model complexity.

### Architecture Pipeline

```text
             Input Waste Image
                     |
                     v
             Image Resizing
                224 x 224
                     |
                     v
             Data Augmentation
                     |
                     v
                MobileNetV2
             (ImageNet Weights)
                     |
                     v
           Global Average Pooling
                     |
                     v
             Batch Normalization
                     |
                     v
                 Dropout
                   (0.3)
                     |
                     v
             Fully Connected
                 Dense (128)
                     |
                     v
                Softmax Layer
                Dense (6)
                     |
                     v
             Predicted Waste Class
```

### Model Configuration

| Component | Configuration |
|---|---|
| Backbone | MobileNetV2 |
| Pretrained weights | ImageNet |
| Input resolution | 224 × 224 |
| Number of classes | 6 |
| Pooling | Global Average Pooling |
| Normalization | Batch Normalization |
| Regularization | Dropout (0.3) |
| Hidden Dense Layer | 128 neurons |
| Output Activation | Softmax |
| Loss Function | Categorical Crossentropy |
| Optimizer | Adam |

## 🔬 Training Methodology

The model is trained using a two-stage transfer learning approach.

### Stage 1: Feature Extraction

Initially, the pretrained MobileNetV2 backbone is frozen, and only the newly added classification head is trained.

- Optimizer: Adam
- Learning Rate: 0.0001
- Maximum Epochs: 25
- Loss Function: Categorical Crossentropy
- Class Weighting: Balanced class weights

This stage allows the classification head to learn waste-specific features without modifying the pretrained backbone.

### Stage 2: Fine-Tuning

After training the classification head, selected layers of MobileNetV2 are unfrozen to adapt pretrained features to the waste classification task.

- Optimizer: Adam
- Learning Rate: 0.00001
- Maximum Epochs: 20
- Trainable Backbone Layers: Last 50 layers
- Batch Normalization layers in the selected backbone section remain frozen.
- Gradient Clipping: 1.0

Fine-tuning enables the model to learn more task-specific visual representations.

### Data Augmentation

The following augmentation techniques are applied during training:

- Random Horizontal Flip
- Random Rotation (0.05)
- Random Translation (0.1, 0.1)
- Random Zoom (0.2)

These transformations help improve model generalization and reduce overfitting.

### Training Optimization

Additional techniques used include:

- Mixed Precision Training
- Early Stopping
- ReduceLROnPlateau
- Model Checkpointing
- TensorFlow Data Pipeline Optimization
- Balanced Class Weights

## 📊 Experimental Results

The model was evaluated on the validation dataset using a confusion matrix and classification metrics.

### Overall Performance

The following results are calculated from the displayed confusion matrix.

| Metric | Score |
|---|---:|
| Accuracy | 96.05% |
| Weighted Precision | 96.10% |
| Weighted Recall | 96.05% |
| Weighted F1-Score | 96.05% |
| Macro F1-Score | 95.99% |

**Validation samples:** 5,500

### Confusion Matrix

The confusion matrix represents the classification performance across all six waste categories.

![Confusion Matrix](images/confusion_matrix.png)

### Normalized Confusion Matrix

The normalized confusion matrix shows the proportion of correctly and incorrectly classified samples for each actual category.

![Normalized Confusion Matrix](images/normalized_confusion_matrix.png)

### Training Performance

The model was trained using two phases: initial feature extraction followed by fine-tuning.

![Accuracy and Loss Curves](images/training_curves.png)

The training curves illustrate the changes in training and validation accuracy and loss across both training stages.

### Precision, Recall and F1-Score

![Evaluation Metrics](images/evaluation_metrics.png)

### Class-wise Performance

The following metrics are calculated directly from the displayed confusion matrix.

| Waste Category | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Biodegradable | 99.09% | 99.19% | 99.14% |
| Cardboard | 96.91% | 95.17% | 96.04% |
| Metal | 92.47% | 98.96% | 95.60% |
| Other Waste | 95.25% | 93.94% | 94.59% |
| Paper | 95.23% | 96.95% | 96.08% |
| Plastic | 97.07% | 92.02% | 94.48% |

### Key Observations

- Biodegradable waste achieves the highest class-wise F1-score.
- Metal classification achieves particularly high recall.
- Plastic classification achieves 97.07% precision and 92.02% recall.
- Some confusion occurs between plastic and other waste, and between plastic and metal.
- The overall results demonstrate strong classification performance across all six categories.

## ⚙️ Plastic vs Other Waste Classification

Although the model performs six-class classification, its output can also be used for a binary waste segregation decision.

The decision logic is:

```python
if predicted_label == "plastic":
    print("Plastic Bin")
else:
    print("Other Waste Bin")
```

This allows the model to serve as the classification component of a potential automated plastic waste segregation system.

##  Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| TensorFlow / Keras | Deep Learning Framework |
| MobileNetV2 | Transfer Learning Architecture |
| NumPy | Numerical Operations |
| Pandas | Data Processing |
| Matplotlib | Visualization |
| Seaborn | Confusion Matrix Visualization |
| Scikit-learn | Evaluation Metrics |
| Kaggle | Model Training Environment |
| Jupyter Notebook | Experimentation |

##  Repository Structure

```text
Plastic-Waste-Classification/
│
├── README.md
│
├── notebooks/
│   └── waste_classification.ipynb
│
├── artifacts/
│   ├── plastic_model.keras
│   ├── class_indices.json
│   ├── best_head.keras
│   └── best_finetuned.keras
│
├── images/
│   ├── confusion_matrix.png
│   ├── normalized_confusion_matrix.png
│   ├── training_curves.png
│   └── evaluation_metrics.png
│
├── requirements.txt
│
└── .gitignore
```

*Note: The repository structure describes the recommended organization. Include the model artifacts and evaluation images after placing the corresponding files in these directories.*

##  Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Plastic-Waste-Classification.git

cd Plastic-Waste-Classification
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Load the Trained Model

Ensure that the trained model and class mapping JSON file are available inside the `artifacts/` directory.

```python
import json
import numpy as np
import tensorflow as tf

IMG_SIZE = 224

model = tf.keras.models.load_model(
    "artifacts/plastic_model.keras"
)

with open("artifacts/class_indices.json", "r") as f:
    class_indices = json.load(f)

idx_to_class = {
    int(index): label
    for label, index in class_indices.items()
}
```

### 5. Predict Waste Category

```python
def predict_waste(image_path):

    img = tf.keras.utils.load_img(
        image_path,
        target_size=(IMG_SIZE, IMG_SIZE)
    )

    img_array = tf.keras.utils.img_to_array(img)

    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        img_array
    )

    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)[0]

    predicted_idx = int(np.argmax(predictions))

    predicted_label = idx_to_class[predicted_idx]

    confidence = float(predictions[predicted_idx])

    return predicted_label, confidence


label, confidence = predict_waste("sample.jpg")

print("Predicted Category:", label)
print("Confidence:", f"{confidence:.2%}")

if label == "plastic":
    print("Destination: Plastic Bin")
else:
    print("Destination: Other Waste Bin")
```

##  Dataset

The model was trained using a garbage classification image dataset containing six categories.

Dataset directory organization:

```text
garbage dataset/
│
├── training/
│   ├── biodegradable/
│   ├── cardboard/
│   ├── metal/
│   ├── other waste/
│   ├── paper/
│   └── plastic/
│
└── validation/
    ├── biodegradable/
    ├── cardboard/
    ├── metal/
    ├── other waste/
    ├── paper/
    └── plastic/
```

The dataset is loaded using TensorFlow's `image_dataset_from_directory()` utility.

**Dataset source:** Add the original dataset URL and attribution here before publishing.

##  Future Improvements

Potential directions for further development include:

- Develop a real-time waste classification application.
- Integrate the trained model with a camera-based waste detection system.
- Deploy the model on edge devices for low-latency inference.
- Optimize model size and inference speed.
- Integrate hardware components for automatic waste segregation.
- Explore object detection to identify multiple waste objects in a single image.
- Improve plastic recall to reduce missed plastic waste classifications.

##  Author

**Anmol Nakra**

B.Tech Student | Deep Learning | Computer Vision | AI/ML

GitHub: [ANMOLNAKRA](https://github.com/ANMOLNAKRA)

---

##  License

Add an appropriate open-source license after confirming the licensing terms of the dataset and project dependencies.

---

**If you find this project useful, consider giving the repository a star!** ⭐
