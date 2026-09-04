from transformers import Wav2Vec2Model
import torch.nn as nn


class SSLClassifier(nn.Module):
    """
    SSL backbone (wav2vec2 / WavLM / HuBERT -- any HF class exposing the same
    forward-returns-last_hidden_state interface, and a `.feature_extractor`
    submodule with `_freeze_parameters()` for the CNN front-end) + small
    classification head.
    `model_class` defaults to Wav2Vec2Model.
    `forward` returns (logits, pooled_embedding) for training/eval.
    `get_embedding` returns just the pooled backbone embedding.
    """

    def __init__(self, model_checkpoint, model_class=Wav2Vec2Model):
        super().__init__()
        self.pretrained_model = model_class.from_pretrained(model_checkpoint)
        hidden_size = self.pretrained_model.config.hidden_size

        self.fc1 = nn.Linear(hidden_size, 2)
        # self.fc1 = nn.Linear(hidden_size, 128)
        # self.fc2 = nn.Linear(128, 2)

    def apply_freezing(self, freeze: str):
        self.freeze_mode = freeze
        for p in self.parameters():
            p.requires_grad = True

        if freeze == "none":
            pass
        elif freeze == "feature_extractor":
            # Freezes only the CNN front-end.
            self.pretrained_model.feature_extractor._freeze_parameters()
        elif freeze == "backbone":
            # Linear probe: whole backbone frozen, only the head trains.
            for p in self.pretrained_model.parameters():
                p.requires_grad = False
        else:
            raise ValueError(f"Unknown freeze option: {freeze}")

    def train(self, mode=True):
        super().train(mode)
        if mode and getattr(self, "freeze_mode", None) == "backbone":
            self.pretrained_model.eval()
        return self

    def check_freezing(self):
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Trainable params: {trainable:,} | Frozen params: {frozen:,}")

    def get_embedding(self, x):
        hidden_states = self.pretrained_model(x).last_hidden_state
        return hidden_states.mean(dim=1)

    def forward(self, x):
        pooled = self.get_embedding(x)
        # reduced = F.relu(self.fc1(pooled))
        # logits = self.fc2(reduced)
        logits = self.fc1(pooled)
        return logits, pooled