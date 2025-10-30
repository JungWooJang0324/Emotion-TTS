"""
Emotion classification models.
"""
import torch.nn as nn


class EmotionClassifier(nn.Module):
    """Simple emotion classifier for mel-spectrograms."""
    def __init__(self, input_dim=80, hidden_dim=128, num_classes=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, mel):
        """
        Args:
            mel: [B, C, T] where C=input_dim (mel bins), T=time frames
        Returns:
            logits: [B, num_classes]
        """
        # Global average pooling over time dimension
        pooled = mel.mean(dim=2)  # [B, C]
        return self.net(pooled)


class EmotionEncoder(nn.Module):
    """Encoder for emotion conditioning in TTS."""
    def __init__(self, emotion_dim=7, embed_dim=256):
        super().__init__()
        self.embedding = nn.Embedding(emotion_dim, embed_dim)
        
    def forward(self, emotion_ids):
        """
        Args:
            emotion_ids: [B] emotion class indices
        Returns:
            emotion_embeds: [B, embed_dim]
        """
        return self.embedding(emotion_ids)


