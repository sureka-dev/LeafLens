# 🌿 LeafLens – Tomato Leaf Disease Classification

**An AI-powered tomato leaf analysis system using Machine Learning and Deep Learning.**

LeafLens is a machine-learning-based application designed to classify tomato leaf images into three categories: Healthy, Early Blight, and Septoria Leaf Spot.

The application analyses uploaded leaf images, evaluates image quality, predicts the most likely category, and displays prediction confidence. It also provides model insights to help users understand how the classification system performs.

---

## ✨ Features

- **Leaf Image Classification:** Upload a tomato leaf image and receive a prediction.
- **Image Quality Assessment:** Checks image quality and provides warnings when the image may affect prediction.
- **Multiple ML Models:** Compare Random Forest and MobileNetV2 predictions.
- **Confidence Scores:** View prediction confidence and class probabilities.
- **Disease Library:** Explore the three supported tomato leaf categories.
- **Model Insights:** View model evaluation results and performance comparisons.
- **Prediction History:** Review previous scans during the application session.
- **Uncertainty Handling:** The system can abstain from making a prediction when the image is unsuitable or confidence is insufficient.

## 🦠 Supported Categories

| Category | Description |
|---|---|
| Tomato Healthy | Tomato leaves without the supported disease symptoms |
| Tomato Early Blight | Leaf disease associated with early blight |
| Tomato Septoria Leaf Spot | Leaf disease associated with Septoria leaf spot |

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| Scikit-learn | Random Forest model |
| PyTorch | Deep learning model |
| MobileNetV2 | Transfer learning architecture |
| Pandas | Dataset and results processing |
| Pillow (PIL) | Image processing |
| Matplotlib | Evaluation visualizations |

## 📊 Dataset

The project uses the PlantVillage dataset.

- Dataset source: [PlantVillage on Hugging Face](https://huggingface.co/datasets/mohanty/PlantVillage)
- Total selected images: **4,362**
- Supported categories: **3**
- Training images: **2,613**
- Validation images: **871**
- Testing images: **872**

The dataset was divided into training, validation and testing partitions with no plant-group overlap between partitions.

## 🤖 Models Implemented

Two models were developed and evaluated:

1. **Random Forest:** A traditional machine-learning baseline.
2. **MobileNetV2:** A transfer-learning model based on a pretrained convolutional neural network.

### Model Performance

The following results were obtained on the held-out test dataset.

| Evaluation Metric | Random Forest | MobileNetV2 |
|---|---:|---:|
| Accuracy | 98.62% | 94.38% |
| Macro F1-score | 98.52% | 93.64% |
| Expected Calibration Error | 0.0036 | 0.0172 |

**Observation:** Random Forest achieved higher accuracy and macro F1-score than MobileNetV2 on the current held-out test set.

These results apply to the selected dataset and evaluation setup. They should not be interpreted as guaranteed performance on real-world photographs.

## 🏗️ Project Structure

```text
LeafLens/
│
├── app.py
│
├── src/
│   ├── config.py
│   ├── models.py
│   └── predict.py
│
├── models/
│   ├── baseline.joblib
│   ├── transfer.pt
│   └── calibration files
│
├── results/
│   ├── evaluation reports
│   ├── confusion matrices
│   └── performance visualizations
│
├── data/
│   └── dataset and manifest
│
├── requirements.txt
├── README.md
└── .gitignore
```

*The structure above represents the main project components. Keep your actual repository structure consistent with the files you upload.*

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd LeafLens
```

Replace `YOUR_REPOSITORY_URL` with your GitHub repository URL.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser at the local Streamlit address.

## 🧪 Testing and Evaluation

The project includes:

- Training, validation and held-out test evaluation.
- Accuracy and macro F1-score comparison.
- Confusion matrix analysis.
- Per-class performance evaluation.
- Confidence calibration.
- Robustness testing using controlled image transformations.

Robustness experiments showed that image quality and lighting variations can affect prediction performance. Additional testing with diverse real-world images is required.

## ⚠️ Limitations

- The current application supports only three tomato leaf categories.
- Performance may vary with lighting, image quality, background clutter and camera conditions.
- The dataset is not a complete representation of all real-world tomato leaf conditions.
- Predictions should be treated as model outputs, not professional agricultural diagnoses.
- Further validation is needed before practical agricultural deployment.

## 🔮 Future Enhancements

- Support for additional crops and diseases.
- Larger and more diverse real-world datasets.
- Improved performance under different lighting conditions.
- Additional image-quality checks.
- Deployment as a cloud-hosted application.
- Integration of agricultural guidance from verified sources.

## 👩‍💻 Author

**Sureka M S**  
B.Tech – Artificial Intelligence and Data Science  
SKP Engineering College

## 📄 License

This project is developed for academic and internship purposes. Add an appropriate open-source license before permitting reuse or redistribution.

---

**LeafLens – Making plant health analysis smarter through AI.** 🌱
