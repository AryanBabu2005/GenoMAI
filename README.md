# 🧬 GenoMAI — AI-Powered DNA Sequence Classification

GenoMAI is a full-stack bioinformatics web application that leverages deep learning to classify DNA sequences using k-mer encoding and a CNN-based architecture.  
The platform is designed with a biotech-startup–grade UI and provides both a web interface and REST API for real-world usability.

---

## 🚀 Key Features

- 🧠 Deep Learning–based DNA sequence classification
- 🧬 4-mer encoding for genomic feature extraction
- 📊 Confidence-based prediction output
- 🌐 Interactive web interface (biotech-grade UI)
- 🔌 REST API for programmatic access
- ⚙️ Deployment-ready architecture

---

## 🧪 Tech Stack

**Machine Learning**
- TensorFlow / Keras (CNN)
- Scikit-learn
- NumPy, Pandas

**Backend**
- Python
- Flask (REST API + Web App)

**Frontend**
- HTML5
- CSS3 (modern biotech UI)
- JavaScript (real-time validation & UX)

---

## 🧠 Model Architecture

- 4-mer integer encoding of DNA sequences
- 1D Convolutional Neural Network
- GlobalMaxPooling for length-agnostic inference
- Softmax output with confidence score

---

## 🖥️ Application Screenshots

### 🔬 DNA Sequence Analysis Interface
![Home UI](screenshots/home.png)

### 📊 Prediction Result with Confidence Score
![Prediction Result](screenshots/result.png)

---

## 📡 REST API Usage

**Endpoint**


git clone https://github.com/AryanBabu2005/GenoMAI.git
cd GenoMAI
pip install -r requirements.txt
python web/app.py

Aryan Babu
B.Tech (IT & MI) | AI & Bioinformatics