import torch
import math


def mse(original, reconstructed):

    return torch.mean(
        (original - reconstructed) ** 2
    ).item()



def psnr(original, reconstructed):

    mse_value = mse(
        original,
        reconstructed
    )


    if mse_value == 0:
        return 100


    return 10 * math.log10(
        1 / mse_value
    )