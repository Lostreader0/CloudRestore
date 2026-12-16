# 🌌 CloudRestore

### See Beyond the Clouds.

An AI-powered satellite image restoration system that reconstructs cloud-obscured imagery using deep learning, presented through an immersive 3D optical satellite interface.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-6930C3?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-Deep_Learning-7400B8?style=for-the-badge&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/React-Frontend-5390D9?style=for-the-badge&logo=react&logoColor=white"/>
  <img src="https://img.shields.io/badge/Three.js-3D_Experience-48BFE3?style=for-the-badge&logo=threedotjs&logoColor=white"/>
  <img src="https://img.shields.io/badge/Flask-API-64DFDF?style=for-the-badge&logo=flask&logoColor=black"/>
  <img src="https://img.shields.io/badge/Docker-Deployment-80FFDB?style=for-the-badge&logo=docker&logoColor=black"/>
</p>

---

## 🛰️ Overview

Cloud coverage is a major limitation in optical satellite imagery, affecting environmental monitoring, agricultural analysis, disaster assessment and land observation.

**CloudRestore** explores how deep learning can reconstruct cloud-obscured regions of satellite images using three neural network architectures.

The project combines computer vision, generative AI and interactive 3D visualization to transform a conventional machine learning workflow into an immersive satellite observation experience.

## ✨ Features

- AI-powered satellite image reconstruction
- Interactive 3D satellite and optical aperture interface
- Custom satellite image upload
- Cloud opacity mask visualization
- Before-and-after reconstruction comparison
- Sample satellite imagery
- Multiple trained deep learning architectures
- Real model inference through a Flask API
- Docker-based deployment

## 🧠 Deep Learning Architectures

| Model | Architecture | Purpose |
|---|---|---|
| Autoencoder | Convolutional encoder-decoder | Baseline image reconstruction |
| U-Net | Encoder-decoder with skip connections | Spatial detail preservation |
| Pix2Pix | Conditional GAN | Generative image restoration |

U-Net was selected as the best-performing model based on validation cloud-region MAE.

## 📊 Model Performance

| Model | PSNR ↑ | SSIM ↑ | Cloud MAE ↓ |
|---|---:|---:|---:|
| Cloudy Baseline | 13.18 | 0.5158 | 0.3588 |
| Autoencoder | 30.31 | 0.8448 | 0.0427 |
| U-Net | **32.05** | 0.8844 | **0.0359** |
| Pix2Pix | 32.01 | **0.8884** | 0.0365 |

- **PSNR:** Measures reconstruction quality.
- **SSIM:** Measures structural similarity.
- **Cloud MAE:** Measures reconstruction error within cloud-covered regions.

## 🔬 Dataset & Methodology

The project uses the **EuroSAT RGB dataset**, with synthetic cloud augmentation to generate paired training examples.

- 3,000 satellite image samples
- 64 × 64 RGB imagery
- Synthetic cloud opacity masks
- Supervised image-to-image reconstruction
- Four-channel input: RGB + cloud mask
- Three-channel reconstructed RGB output

### Processing Pipeline

```mermaid
flowchart TD
    A[Satellite Image] --> B[Cloud Opacity Mask]
    B --> C[Image Preprocessing]
    C --> D[Four Channel Input]
    D --> E[Deep Learning Model]
    E --> F[Image Reconstruction]
    F --> G[Restored Satellite Image]
    G --> H[Interactive Visualization]
```

## ⚙️ Technology Stack

| Layer | Technologies |
|---|---|
| Deep Learning | TensorFlow, Keras |
| Image Processing | NumPy, Pillow |
| Backend | Python, Flask |
| Frontend | React, TypeScript, Tailwind CSS |
| 3D Visualization | Three.js, WebGL |
| Build System | Vite |
| Model Training | Kaggle |
| Deployment | Docker, Render |

## 📂 Project Structure

```text
CloudRestore/
├── frontend/
│   ├── src/
│   ├── public/
│   │   └── samples/
│   ├── package.json
│   └── vite.config.js
├── models/
├── notebooks/
│   └── CloudRestore_Kaggle.ipynb
├── reference/
│   └── original_gemini.tsx
├── app.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### Clone the repository

```bash
git clone https://github.com/Lostreader0/CloudRestore.git
cd CloudRestore
```

### Install backend dependencies

```bash
python -m venv .venv
```

Activate the environment and install dependencies:

```bash
pip install -r requirements.txt
```

### Build the frontend

```bash
cd frontend
npm ci
npm run build
cd ..
```

Copy the generated `frontend/dist` directory into the project root as `dist`.

### Run the application

```bash
python app.py
```

Open `http://localhost:8501` in your browser.

### Run with Docker

```bash
docker build -t cloudrestore .
docker run -p 10000:10000 cloudrestore
```

## 🌍 Potential Applications

- Environmental monitoring
- Agricultural land observation
- Disaster impact assessment
- Remote sensing research
- Geospatial image analysis

## ⚠️ Limitations

CloudRestore is an experimental research prototype trained on synthetically cloud-obscured EuroSAT imagery.

Reconstructed pixels represent model predictions rather than verified observations. The system has not been validated on naturally cloud-covered satellite imagery and should not be used for operational geospatial decision-making.

## 🔭 Future Scope

- Training on naturally cloud-covered satellite imagery
- Higher-resolution image reconstruction
- Multispectral satellite image support
- SAR-optical data fusion
- Reconstruction uncertainty estimation

## 👩‍💻 Author

**Dhriti Gupta**

B.Tech Computer Science and Engineering  
SRM Institute of Science and Technology

[![GitHub](https://img.shields.io/badge/GitHub-Lostreader0-181717?style=for-the-badge&logo=github)](https://github.com/Lostreader0)

---

<p align="center">
  <b>CloudRestore — See Beyond the Clouds.</b>
  <br/>
  Deep Learning × Remote Sensing × Immersive Visualization
</p>