import torch
import torch.nn as nn
import torch.nn.functional as F

class EmotionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(2, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )
    def forward(self, Ev, Et):
        x = torch.stack([Ev, Et], dim=-1)
        return torch.tanh(self.fc(x).squeeze(-1))

class EmotionGatedModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()

        # Base
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )


        self.base_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        # Emotion Gate
        self.gate = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, f, Emotion):
        """
        f: [B,T,D]
        Emotion: [B,T]
        """
        # Base score
        h, _ = self.lstm(f)
        base_score = self.base_head(h).squeeze(-1)   # [B,T]

        # Gate
        gate = self.gate(Emotion.unsqueeze(-1)).squeeze(-1)  # [B,T]

        # Fusion
        final_score = base_score + 0.3 * base_score * gate

        return final_score