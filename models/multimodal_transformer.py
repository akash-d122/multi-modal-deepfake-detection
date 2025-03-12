import torch
import torch.nn as nn
from transformers import ViTModel, Wav2Vec2Model

class MultiModalDeepfakeDetector(nn.Module):
    def __init__(self):
        super(MultiModalDeepfakeDetector, self).__init__()
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224")
        self.wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
        
        self.video_fc = nn.Linear(self.vit.config.hidden_size, 512)
        self.audio_fc = nn.Linear(self.wav2vec.config.hidden_size, 512)
        
        self.cross_attention = nn.MultiheadAttention(embed_dim=512, num_heads=8)
        self.final_fc = nn.Linear(512, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, video_frames, audio_waveform):
        video_features = self.vit(video_frames).last_hidden_state[:, 0, :]
        audio_features = self.wav2vec(audio_waveform).last_hidden_state[:, 0, :]

        video_proj = self.video_fc(video_features)
        audio_proj = self.audio_fc(audio_features)

        fusion_output, _ = self.cross_attention(video_proj.unsqueeze(1), audio_proj.unsqueeze(1), audio_proj.unsqueeze(1))
        deepfake_score = self.sigmoid(self.final_fc(fusion_output.squeeze(1)))

        return deepfake_score
