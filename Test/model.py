import torch
from diffusers import UNet2DModel


def load_model():
    # GPU or CPU?
    # Default GPU with Cuda, if not then CPU
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # Get pretrained Model object U-Net in Hugging Face
    # AKA use model ddpm-cifar10-32
    model = UNet2DModel.from_pretrained(
        "google/ddpm-cifar10-32"
    )

    # Model to device pick
    model.to(device)
    # Turn on Evaluation mode
    model.eval()

    # Return model DDPM & CPU/GPU
    return model, device