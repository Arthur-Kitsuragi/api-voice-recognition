git clone https://github.com/Arthur-Kitsuragi/api-voice-recognition

cd api-voice-recognition

docker build -t voice-recognition-app .

docker run -d --gpus all -p 5000:5000 voice-recognition-app

open your browser and go to http://localhost:5000/docs

pytest -v tests/ (another tests)
