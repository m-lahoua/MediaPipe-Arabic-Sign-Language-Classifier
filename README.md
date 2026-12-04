# Arabic Sign Language Detection System

A real-time **Arabic Sign Language (ArSL)** recognition pipeline built with **OpenCV**, **MediaPipe Hands**, **NumPy**, and **scikit-learn (`RandomForestClassifier`)** to classify **45 sign classes** (34 Arabic alphabet/Hamza variants and digits `0`–`10`, including two-hand signs) from live webcam video.

## Overview

Raw video pixels introduce heavy variance from backgrounds, lighting, skin tone, and camera distance, while small datasets risk overfitting deep neural networks. This project extracts a position- and scale-invariant **108-dimensional geometric feature vector** (`54` features per hand, zero-padded when only one hand is detected) from MediaPipe hand landmarks and trains a Random Forest model capable of real-time inference with confidence scores.

## Key Features

* **45-Class ArSL Coverage:** Supports Arabic letters, Hamza forms (`0`–`33`), and digits `0`–`10` (`34`–`44`), including multi-hand signs.
* **108-Feature Geometric Representation:** Computes `42` bounding-box-normalized `(x, y)` coordinates, `5` fingertip-to-wrist distances, `5` finger joint angles, `1` palm width metric, and `1` hand aspect ratio per hand, sorted left-to-right.
* **Multi-Signer Evaluation Protocols:** Benchmarks generalization across three setups—Protocol 1 (Mixed 80/20 stratified split), Protocol 2 (Leave-One-Subject-Out / LOSO), and Protocol 3 (Custom Cross-Person split).
* **Real-Time Webcam Overlay:** Displays tracked hand skeletons, bounding boxes, predicted ArSL labels, and prediction confidence (`predict_proba`) on live video.

## Tech Stack

* **Language:** Python 3.11
* **Computer Vision & Hand Landmarks:** `opencv-python`, `mediapipe`
* **Numerical & ML Stack:** `numpy`, `scikit-learn` (`RandomForestClassifier`, `train_test_split`, metrics)

## Pipeline & Repository Structure

* `0_collect_imgs.py` — Captures webcam samples (`50` images per class across `45` classes) into numbered class folders.
* `0_recollect_single_class.py` — Re-captures `50` samples for a single target class ID without redoing the full dataset.
* `1_create_dataset_combined.py` — Extracts 108-element feature vectors from signer directories (`./data/data-mohammed-lahoua`, `./data/data-ayman-hayyani`) with signer tags and saves `./data/data_combined.pickle`.
* `2_train_protocol1_mixed.py` — Trains and evaluates a Random Forest classifier on an 80/20 stratified split of pooled multi-signer data (`./models/model_protocol1.p`).
* `2_train_protocol2_loso.py` — Runs bidirectional LOSO cross-person validation (`Mohammed → Ayman` and `Ayman → Mohammed`) and saves `./models/model_protocol2_run1.p` and `./models/model_protocol2_run2.p`.
* `2_train_protocol3_custom.py` — Alternates training and test signers across class halves so every class is tested on an unseen signer for that gesture (`./models/model_protocol3.p`).
* `3_inference_classifier_advanced.py` — Runs real-time webcam inference, landmark drawing, bounding boxes, and confidence display (press `q` to quit).
* `requirements.txt` — Core Python dependencies (`opencv-python`, `mediapipe`, `scikit-learn`).
* `Technical_Report.docx` — Full project report detailing methodology, feature engineering, protocol results, limitations, and user-enrollment deployment notes.

## Getting Started

```bash
# 1. Create and activate a virtual environment, then install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Collect or prepare image folders under ./data/, then build the combined dataset
python 1_create_dataset_combined.py

# 3. Train a model (Protocol 1, 2, or 3)
python 2_train_protocol1_mixed.py

# 4. Run real-time webcam detection
python 3_inference_classifier_advanced.py
