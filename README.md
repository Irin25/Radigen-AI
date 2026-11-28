# 🩻 Radigen AI – Explainable, Personalized, Chest Xray Analysis and Reporting

**An AI-powered radiology assistant for chest X-ray analysis, explainable disease classification, and automated medical report generation.**

Radigen AI is a multimodal AI-based radiology assistant designed to support the interpretation of chest X-ray images by combining deep learning, explainable AI, and generative AI.

The system aims to classify multiple conditions from chest X-ray images, generate context-aware radiology reports, and provide explainable visual insights to help users understand the model's predictions.

## 🎯 Project Objectives

- Develop a deep learning model for multi-label chest X-ray classification.
- Generate natural-language radiology reports using Generative AI.
- Improve model interpretability through Explainable AI techniques.
- Integrate a Retrieval-Augmented Generation (RAG) pipeline for context-aware medical information retrieval.
- Provide an interactive interface for image analysis and AI-assisted reporting.

## ✨ Key Features

### 1. Chest X-ray Classification
- Deep learning-based multi-label classification.
- Swin Transformer architecture for medical image analysis.
- Detection of multiple abnormalities.

### 2. Explainable AI
- Grad-CAM-based visual explanations.
- Attention visualization to highlight important image regions.
- Improved transparency and interpretability of model predictions.

### 3. AI-Powered Report Generation
- Generative AI-based radiology report generation.
- BioGPT integration for biomedical language understanding.
- Context-aware descriptions based on classification results.

### 4. Retrieval-Augmented Generation (RAG)
- Medical knowledge retrieval from reference documents and clinical guidelines.
- FAISS-based vector similarity search.
- LangChain-based retrieval and question-answering pipeline.
- AI-powered chatbot for querying medical information.

## 🧠 Supported Conditions

The classification system is designed to identify the following eight categories:

| No. | Condition |
|---|---|
| 1 | Atelectasis |
| 2 | Cardiomegaly |
| 3 | Consolidation |
| 4 | Edema |
| 5 | Pleural Effusion |
| 6 | Pneumonia |
| 7 | Pneumothorax |
| 8 | No Finding |

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Languages | Python |
| Deep Learning | PyTorch |
| Model Architecture | Swin Transformer |
| Generative AI | BioGPT |
| Explainable AI | Grad-CAM, Attention Visualization |
| RAG Framework | LangChain |
| Vector Database | FAISS |
| Backend | Flask |
| Frontend | Svelte |
| Medical Datasets | NIH ChestX-ray, CheXpert, MIMIC-CXR |

## 🏗️ System Architecture

The proposed system follows a multimodal pipeline combining image-based analysis and medical language processing.

1. **Image Input:** Upload a chest X-ray image.
2. **Preprocessing:** Prepare the image for deep learning inference.
3. **Disease Classification:** A Swin Transformer-based model predicts the presence of thoracic conditions.
4. **Explainability:** Generate visual explanations highlighting relevant image regions.
5. **Report Generation:** Generate a natural-language report using a biomedical language model.
6. **Medical Knowledge Retrieval:** Retrieve relevant information from medical reference documents using RAG.
7. **User Interaction:** Present predictions, explanations, reports, and chatbot responses through the application interface.

## 📊 Datasets

The project explores publicly available chest X-ray datasets:

- **NIH ChestX-ray14:** Large-scale chest X-ray dataset for thoracic disease classification.
- **CheXpert:** Chest radiographs with associated labels for supervised learning.
- **MIMIC-CXR:** Large-scale chest radiograph dataset with associated radiology reports.

Dataset usage is subject to the respective access requirements and licensing conditions.

## 🚀 Development Status

**Project Status: In Development**

The project is being developed incrementally, with model development, evaluation, explainability, report generation, and application integration forming the major development stages.

## ⚠️ Disclaimer

Radigen AI is an academic project developed for research and educational purposes. It is not intended to replace professional radiologists, provide definitive diagnoses, or serve as a standalone clinical decision-making system.

---

*Exploring the intersection of Deep Learning, Explainable AI, and Generative AI in medical imaging.*
