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

```text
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
```

## Installation

Clone the repository:

```bash
git clone https://github.com/prashanthmarleni-ui/Movie-Sentiment-Analysis.git
```

Open the project folder:

```bash
cd Movie-Sentiment-Analysis
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Model Setup

The trained DistilBERT model is hosted separately on Hugging Face because the model weights are too large to include in the GitHub repository.

**Hugging Face Model Repository:**

https://huggingface.co/SRIKATH111/movie-sentiment-distilbert

Install the Hugging Face Hub library:

```bash
pip install huggingface_hub
```

Download the trained model into the project directory:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='SRIKATH111/movie-sentiment-distilbert', local_dir='model')"
```

After downloading, ensure that the `model` folder contains the configuration, model weights and tokenizer files.

## Run the Application

Start the Flask application:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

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

Trained Model Repository:

https://huggingface.co/SRIKATH111/movie-sentiment-distilbert

## Academic Project

**Module:** CMP020L016 – Deep Learning Applications

**Project:** Movie Review Sentiment Analysis
