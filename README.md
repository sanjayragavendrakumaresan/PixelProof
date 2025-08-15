# PixelProof

**See Beyond the Pixels.**

PixelProof is a machine-learning-powered web application that analyzes images and predicts whether they are authentic photographs or AI-generated images.

It combines three traditional machine learning classifiers — Logistic Regression, Decision Tree, and Random Forest — using a majority-voting approach to produce a final prediction.

## Features

- **Image Classification:** Classifies uploaded images as REAL or AI-GENERATED.
- **Three ML Models:** Uses Logistic Regression, Decision Tree, and Random Forest.
- **Dimensionality Reduction:** Applies Principal Component Analysis (PCA) to reduce image feature dimensions.
- **Image Preprocessing:** Resizes images, normalizes pixel values, and applies feature scaling.
- **Majority Voting:** Combines predictions from all three classifiers.
- **Model Comparison:** Evaluates models using accuracy, precision, recall, F1-score, and ROC-AUC.
- **Performance Dashboard:** Displays model comparison charts, confusion matrices, training times, and PCA explained variance.
- **Flask Backend:** Provides a web interface and REST API for image predictions.

## Architecture

```text
             INPUT IMAGE
                  |
                  v
          Image Preprocessing
                  |
          Resize to 32 x 32
                  |
          Normalize Pixel Values
                  |
                  v
            StandardScaler
                  |
                  v
                 PCA
                  |
          Reduced Feature Set
                  |
       +----------+----------+
       |          |          |
       v          v          v
   Logistic    Decision   Random
  Regression    Tree      Forest
       |          |          |
       +----------+----------+
                  |
                  v
            Majority Voting
                  |
          +-------+-------+
          |               |
          v               v
         REAL       AI-GENERATED
```

## Machine Learning Models

| Model | Purpose |
|---|---|
| Logistic Regression | Linear classification |
| Decision Tree | Rule-based classification |
| Random Forest | Ensemble-based classification |

The final prediction is determined by combining the three model outputs. When the models disagree or produce uncertain results, the application also considers their average predicted probabilities.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Machine Learning | Scikit-learn |
| Numerical Processing | NumPy |
| Image Processing | Pillow |
| Dimensionality Reduction | PCA |
| Data Visualization | Matplotlib, Seaborn |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Docker, Gunicorn |

## Dataset

PixelProof is designed to work with the **CIFAKE – Real and AI-Generated Synthetic Images** dataset.

Dataset: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

The dataset contains:
- Real photographs.
- AI-generated synthetic images.

Download and organize the dataset using the following structure:

```text
dataset/
├── train/
│   ├── REAL/
│   └── FAKE/
│
└── test/
    ├── REAL/
    └── FAKE/
```

The dataset is intentionally excluded from version control.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/sanjayragavendrakumaresan/PixelProof.git
cd PixelProof
```

### 2. Create a virtual environment

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download CIFAKE and organize it according to the dataset structure above.

### 5. Train the models

```bash
python train.py
```

The training pipeline performs preprocessing, feature scaling, PCA transformation, model training, evaluation, and visualization generation.

Generated model artifacts are stored in the `models/` directory.

### 6. Start the Flask application

```bash
python app.py
```

Open your browser:

```text
http://localhost:3000
```

## Project Structure

```text
PixelProof/
│
├── models/
│   └── results.json
│
├── static/
│   ├── charts/
│   ├── css/
│   └── js/
│
├── templates/
│   ├── index.html
│   ├── dashboard.html
│   └── predict.html
│
├── dataset/
│
├── app.py
├── train.py
├── architecture.md
├── requirements.txt
├── Dockerfile
└── README.md
```

Note: Trained `.pkl` model artifacts and datasets are generated or stored locally and are not included in the repository by default.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Home page |
| GET | `/dashboard` | Model performance dashboard |
| GET | `/predict` | Image prediction page |
| GET | `/healthz` | Application health check |
| GET | `/api/results` | Retrieve model evaluation results |
| POST | `/api/predict` | Analyze an uploaded image |

### Prediction API

Endpoint:

```text
POST /api/predict
```

Request format: `multipart/form-data`

Parameter:

```text
image: <image file>
```

The API returns the predicted verdict, confidence values, individual model predictions, and voting results.

## Model Evaluation

PixelProof evaluates its classifiers using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Training Time

Visual performance reports are generated during training and stored under:

```text
static/charts/
```

## Docker Deployment

Build the Docker image:

```bash
docker build -t pixelproof .
```

Run the container:

```bash
docker run -p 3000:3000 pixelproof
```

Open:

```text
http://localhost:3000
```

Ensure the required trained model artifacts are available inside the container when deploying the prediction functionality.

## Limitations

- Classification performance depends on the quality and diversity of training data.
- PCA reduces feature dimensionality but may discard useful information.
- Traditional machine learning models may struggle with images generated by unseen AI models.
- Dataset-specific patterns can influence classification results.
- Predictions should be treated as estimates, not definitive proof of image authenticity.

## Future Improvements

- Expand training data to include multiple AI image generators.
- Evaluate generalization on independent datasets.
- Explore deep learning-based feature extraction.
- Add explainability and confidence visualization.
- Improve robustness against image compression and resizing.
- Introduce batch image analysis.

## License

This project is currently available for educational and research purposes. A formal open-source license can be added separately.

---

**PixelProof — See Beyond the Pixels.**