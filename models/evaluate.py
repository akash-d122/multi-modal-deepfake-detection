import torch
from multimodal_transformer import MultiModalDeepfakeDetector
from datasets import DeepfakeDataset
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset = DeepfakeDataset("data/test")
dataloader = DataLoader(dataset, batch_size=8, shuffle=False)

model = MultiModalDeepfakeDetector().to(device)
model.load_state_dict(torch.load("model_checkpoint.pth"))
model.eval()

correct = 0
total = 0
with torch.no_grad():
    for video_frames, audio_waveform, labels in dataloader:
        video_frames, audio_waveform, labels = video_frames.to(device), audio_waveform.to(device), labels.to(device)
        outputs = model(video_frames, audio_waveform).squeeze()
        predictions = (outputs > 0.5).float()
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = correct / total
print(f"Test Accuracy: {accuracy * 100:.2f}%")
