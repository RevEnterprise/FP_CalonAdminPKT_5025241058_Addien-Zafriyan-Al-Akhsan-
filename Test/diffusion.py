import torch


def add_noise(
        scheduler,
        image,
        timestep,
        device
):

    # Image & timestep to CPU/GPU
    image = image.to(device)
    timestep = timestep.to(device)

    # Generate noise Gaussian
    noise = torch.randn_like(image, device=device)

    # Add noise 
    noisy_image = scheduler.add_noise(
        image,
        noise,
        timestep
    )

    return noisy_image



def denoise_step(
        model,
        scheduler,
        image,
        timestep
):
    device = next(model.parameters()).device
    # Move to device
    image = image.to(device)
    timestep = timestep.to(device)

    # Move scheduler timesteps to the same device
    scheduler.timesteps = scheduler.timesteps.to(device)

    # Disable gradient calculation during inference
    with torch.no_grad():
         # Predict the noise component using the U-Net model
        noise_prediction = model(
            image,
            timestep
        ).sample

    # Perform one reverse diffusion step to remove noise
    result = scheduler.step(
        noise_prediction,
        timestep,
        image
    ).prev_sample


    return result



def move_scheduler_to_device(
        scheduler,
        device
):

    if hasattr(scheduler, "timesteps"):
        scheduler.timesteps = scheduler.timesteps.to(device)

    if hasattr(scheduler, "betas"):
        scheduler.betas = scheduler.betas.to(device)

    if hasattr(scheduler, "alphas_cumprod"):
        scheduler.alphas_cumprod = scheduler.alphas_cumprod.to(device)

    if hasattr(scheduler, "sqrt_alphas_cumprod"):
        scheduler.sqrt_alphas_cumprod = scheduler.sqrt_alphas_cumprod.to(device)

    if hasattr(scheduler, "sqrt_one_minus_alphas_cumprod"):
        scheduler.sqrt_one_minus_alphas_cumprod = scheduler.sqrt_one_minus_alphas_cumprod.to(device)

    return scheduler