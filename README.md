# Spotify Popularity Predictor

## Project Description
This project is a Flask-based web application that predicts the popularity score of a Spotify track using an Artificial Neural Network (ANN).

The application accepts ten audio features and predicts a popularity score between 0 and 100.

## Dataset
The project uses a Spotify tracks dataset.

**Input Features:**
- Danceability
- Energy
- Loudness
- Speechiness
- Acousticness
- Instrumentalness
- Liveness
- Valence
- Tempo
- Duration (ms)

**Target Variable:** Popularity

## ANN Model
The ANN model contains:
- Input layer with 10 features
- First hidden layer with 64 neurons and ReLU activation
- Second hidden layer with 32 neurons and ReLU activation
- Output layer with 1 neuron

The model was trained using the Adam optimizer and Mean Squared Error loss function.

## Technologies Used
- Python
- Flask
- NumPy
- HTML
- CSS
- Artificial Neural Network

## Project Structure
```text
Spotify-Popularity-Predictor/
├── app.py
├── ann_parameters.json
├── ann_model.keras
├── scaler.pkl
├── feature_names.json
├── requirements.txt
├── templates/
│   ├── index.html
│   └── result.html
└── static/
    └── style.css
```

## Installation
1. Clone the repository:
   `git clone https://github.com/anushaazam/Spotify-Popularity-Predictor.git`

2. Open the project directory:
   `cd Spotify-Popularity-Predictor`

3. Install dependencies:
   `pip install -r requirements.txt`

## Running the Application
Run the following command:
`python app.py`

Open your browser and visit:
`http://127.0.0.1:5000/`

## How to Use
1. Open the application.
2. Enter the ten Spotify audio feature values.
3. Click the Predict button.
4. View the predicted popularity score.

## Deployment
The application is publicly deployed using PythonAnywhere.

Live Application:
https://anushaazam.pythonanywhere.com/

## Author
Student project developed for Lab Task 5.
