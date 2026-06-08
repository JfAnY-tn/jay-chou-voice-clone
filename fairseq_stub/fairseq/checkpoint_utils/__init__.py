import torch

def load_model_ensemble_and_task(filename, suffix="", **kwargs):
    """Minimal stub: load hubert checkpoint without full fairseq."""
    models = []
    for f in filename:
        ckpt = torch.load(f, map_location='cpu', weights_only=False)
        model = ckpt['model']
        models.append(model)
    return models, None, None
