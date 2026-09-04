import torch
import numpy as np
from tqdm import tqdm
from src.networks import SSLClassifier
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model, WavLMModel, HubertModel
from transformers import logging
logging.set_verbosity_error()
from sklearn.metrics import balanced_accuracy_score


# ~90-95M tier: w2v-base, wavlm-base, hubert-base.
# ~300M tier: w2v-large, xlsr (multilingual), wavlm-large.
MODEL_NAMES = {
    "w2v-base": "facebook/wav2vec2-base",
    "w2v-large": "facebook/wav2vec2-large",
    "xlsr": "facebook/wav2vec2-xls-r-300m",
    "wavlm-base": "microsoft/wavlm-base",
    "wavlm-large": "microsoft/wavlm-large",
    "hubert-base": "facebook/hubert-base-ls960",
}

MODEL_CLASSES = {
    "w2v-base": Wav2Vec2Model,
    "w2v-large": Wav2Vec2Model,
    "xlsr": Wav2Vec2Model,
    "wavlm-base": WavLMModel,
    "wavlm-large": WavLMModel,
    "hubert-base": HubertModel,
}


def load_model(model_key, checkpoint_path=None):
    if model_key not in MODEL_NAMES:
        raise ValueError(f"Model '{model_key}' not recognized. "
                          f"Available: {list(MODEL_NAMES.keys())}")

    model_name = MODEL_NAMES[model_key]
    model_class = MODEL_CLASSES[model_key]
    # Wav2Vec2FeatureExtractor.from_pretrained pulls each checkpoint's own
    # preprocessor_config.json -- WavLM/HuBERT repos on the HF hub declare
    # feature_extractor_type: Wav2Vec2FeatureExtractor (same raw-waveform CNN
    # front-end config format), so this generalizes as-is. It also means each
    # checkpoint's own do_normalize flag is respected --important, don't hardcode.
    processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = SSLClassifier(model_name, model_class=model_class)

    start_epoch, min_loss = 0, float("inf")
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        min_loss = checkpoint.get("min_loss", float("inf"))
        print(f"Loaded checkpoint: {checkpoint_path} (epoch {start_epoch})")
    print()
    return model, processor, start_epoch, min_loss

def build_optimizer(model, learning_rate, backbone_lr=None):
    """
    Discriminative learning rates.
    """
    if backbone_lr is None:
        backbone_lr = learning_rate / 100

    backbone_params = [p for p in model.pretrained_model.parameters() if p.requires_grad]
    # head_params = list(model.fc1.parameters()) + list(model.fc2.parameters())
    head_params = list(model.fc1.parameters())
    head_params = [p for p in head_params if p.requires_grad]

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": learning_rate})

    return torch.optim.AdamW(param_groups)


def training_loop(train_loader, model, optim, criterion, device, grad_clip=1.0):
    running_loss, num_total = 0.0, 0.0
    all_labels = []
    all_preds = []

    model.train()

    for batch_x, batch_y in tqdm(train_loader, total=len(train_loader)):
        batch_size = batch_x.size(0)
        num_total += batch_size

        batch_x = batch_x.to(device)
        batch_y = batch_y.view(-1).long().to(device)

        batch_out, _ = model(batch_x)
        batch_loss = criterion(batch_out, batch_y)

        _, batch_pred = batch_out.max(dim=1)
        running_loss += batch_loss.item() * batch_size

        all_labels.extend(batch_y.detach().cpu().numpy())
        all_preds.extend(batch_pred.detach().cpu().numpy())

        optim.zero_grad()
        batch_loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, model.parameters()), grad_clip
            )
        optim.step()

    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    return running_loss / num_total, balanced_acc * 100

@torch.no_grad()
def validation_loop(data_loader, model, criterion, device):
    running_loss, num_total = 0.0, 0.0

    all_labels = []
    all_preds = []

    model.eval()

    for batch_x, batch_y in tqdm(data_loader, total=len(data_loader)):
        batch_size = batch_x.size(0)
        num_total += batch_size

        batch_x = batch_x.to(device)
        batch_y = batch_y.view(-1).long().to(device)
        batch_out, _ = model(batch_x)

        batch_loss = criterion(batch_out, batch_y)
        _, batch_pred = batch_out.max(dim=1)
        running_loss += batch_loss.item() * batch_size

        all_labels.extend(batch_y.detach().cpu().numpy())
        all_preds.extend(batch_pred.detach().cpu().numpy())

    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    return running_loss / num_total, balanced_acc * 100

@torch.no_grad()
def run_inference(data_loader, model, device):
    """
    Runs the model over a dataloader and collects ground-truth labels and
    spoof-class probabilities (softmax over the 2 logits), for AUC/EER computation.
    Labels convention (see data_utils): 0 = bonafide, 1 = spoof.
    """
    all_labels, all_scores = [], []
    model.eval()

    for batch_x, batch_y in tqdm(data_loader, total=len(data_loader)):
        batch_x = batch_x.to(device)
        logits, _ = model(batch_x)
        probs = torch.softmax(logits, dim=1)[:, 1]  # P(spoof)

        all_labels.append(batch_y.view(-1).numpy())
        all_scores.append(probs.cpu().numpy())

    labels = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)
    return labels, scores

@torch.no_grad()
def extract_embeddings(model, data_loader, device):
    all_embeddings = []
    model.eval()

    for batch_inputs, _ in tqdm(data_loader, total=len(data_loader)):
        # NOTE: batch_inputs must be in the shape (B, T) shape.
        embedding = model.get_embedding(batch_inputs.to(device))
        all_embeddings.append(embedding.cpu().numpy())

    emb_matrix = np.vstack(all_embeddings)
    print("Embedding matrix shape:", emb_matrix.shape)
    return emb_matrix