
# Movie Review Sentiment Analysis Using DistilBERT

## Project Overview

This project develops a movie review sentiment analysis application using DistilBERT and Flask.

The application analyses user-submitted movie reviews and classifies them into two categories:

- Positive
- Negative

It also displays prediction confidence, positive probability, negative probability and CPU prediction time.

## Technologies Used

- Python
- DistilBERT
- PyTorch
- Hugging Face Transformers
- Flask
- HTML and CSS
- Google Colab

## Project Structure

Movie-Sentiment-Analysis/
│
├── app.py
├── requirements.txt
├── README.md
├── model/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── tokenizer_config.json
│
└── templates/
    └── index.html

## Installation

Clone the repository:

    git clone https://github.com/prashanthmarleni-ui/Movie-Sentiment-Analysis.git

Open the project folder:

    cd Movie-Sentiment-Analysis

Install dependencies:

    pip install -r requirements.txt

## Model Setup

The trained DistilBERT model files are not included in this repository.

Obtain the trained model folder separately and place it inside the project directory using the folder name:

    model/

Ensure that the model folder contains the required configuration, weights and tokenizer files.

## Run the Application

Start the Flask application:

    python app.py

Open your browser and visit:

    http://127.0.0.1:5000/

## Application Features

- Movie review sentiment classification.
- Positive and negative predictions.
- Prediction confidence percentage.
- Positive and negative probability scores.
- CPU prediction time measurement.
- Empty input validation.

## Dataset

Rotten Tomatoes Movie Review Dataset:

https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes

## Model

DistilBERT:

https://huggingface.co/distilbert/distilbert-base-uncased

## Academic Project

Module: CMP020L016 – Deep Learning Applications

Project: Movie Review Sentiment Analysis
