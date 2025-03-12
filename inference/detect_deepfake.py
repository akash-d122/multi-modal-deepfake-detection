import torch
import cv2
import librosa
from multimodal_transformer import MultiModalDeepfakeDetector

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MultiModalDeepfakeDetector().to(device)
model.load_state_dict(torch.load("model_checkpoint.pth"))
model.eval()

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (224, 224))
        frames.append(frame)
    cap.release()
    return torch.tensor(frames).permute(0, 3, 1, 2).float().to(device)

def process_audio(audio_path):
    waveform, _ = librosa.load(audio_path, sr=16000)
    return torch.tensor(waveform).unsqueeze(0).to(device)

video_tensor = process_video("sample.mp4")
audio_tensor = process_audio("sample.wav")

with torch.no_grad():
    deepfake_score = model(video_tensor, audio_tensor).item()

print(f"Deepfake Probability: {deepfake_score:.4f}")
