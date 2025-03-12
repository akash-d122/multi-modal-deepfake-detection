import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from multimodal_transformer import MultiModalDeepfakeDetector

# Assume dataset class is implemented
from datasets import DeepfakeDataset  

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = DeepfakeDataset("data/train")
dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

model = MultiModalDeepfakeDetector().to(device)
criterion = torch.nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(10):
    model.train()
    for video_frames, audio_waveform, labels in dataloader:
        video_frames, audio_waveform, labels = video_frames.to(device), audio_waveform.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(video_frames, audio_waveform)
        loss = criterion(outputs.squeeze(), labels.float())
        loss.backward()
        optimizer.step()

    print(f"Epoch [{epoch+1}/10], Loss: {loss.item():.4f}")
