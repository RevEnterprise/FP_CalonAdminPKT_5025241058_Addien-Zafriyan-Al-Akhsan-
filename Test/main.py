import torch
import matplotlib.pyplot as plt
import numpy as np

from scheduler import get_scheduler
from dataset import get_images
from model import load_model
from diffusion import add_noise, denoise_step, move_scheduler_to_device
from evaluation import mse, psnr



# ======================
# Load image and model
# ======================

# Get 10 image, 10 random unique number (seed set at 42), dataset.py 
images, indices = get_images(
    num_images=10,
    seed=42
)

# Get DDPM model, CPU/GPU?, model.py
model, device = load_model()



# ======================
# Experiment setup
# ======================

# Three type of timestep scheduler 
scheduler_names = [
    "linear",
    "cosine",
    "exponential"
]

# Test Timesteps experimet
test_timesteps = [
    100,
    300,
    500,
    700,
    900
]

results = {}

# For all scheduler
for name in scheduler_names:

    results[name] = {}

    # For all test timesteps
    for t in test_timesteps:

        # Put dir name:timestep, for all mse & psnr value from experience
        results[name][t] = {

            "mse": [],
            "psnr": []
        }


# ======================
# Run experiment
# ======================

# for all image get before
for img_id, image in enumerate(images):

    # put on the same device as the Model
    image = image.to(device)

    # print progress
    print(f"\nImage {img_id+1}/{len(images)}")

    # for all scheduler
    for name in scheduler_names:
        # print scheduler currenly use
        print("\nTesting:", name)
        # Pick the correct scheduler! scheduler.py
        scheduler = get_scheduler(name)
        # Initialize scheduler timestep into the 1000 (technically 900 is enough)
        scheduler.set_timesteps(1000)
        # Put the schduler into the correct device, CPU/GPU, diffusion.py
        scheduler = move_scheduler_to_device(
            scheduler,
            device
        )
        # for all possible the timestep for the experiment 
        for t in test_timesteps:
            # print timestep type
            print(
                "  timestep:",
                t
            )
            # turn integer into tensor 
            timestep = torch.tensor(
                [t],
                device=device
            )

            # Forward diffusion
            # time to add some noise! by the timesteps, diffusion
            noisy = add_noise(
                scheduler,
                image,
                timestep,
                device
            )
            # Reverse diffusion
            # time to remove some noises! diffusion.py
            sample = noisy
            for step in scheduler.timesteps:
                if step.item() <= t:
                    sample = denoise_step(
                        model,
                        scheduler,
                        sample,
                        step
                    )
            # Evaluation
            # ----------------------
            current_mse = mse(
                image,
                sample
            )
            current_psnr = psnr(
                image,
                sample
            )


            # save result
            results[name][t]["mse"].append(current_mse)
            results[name][t]["psnr"].append(current_psnr)

            # for the first image, safe as a sample for vizualiation 
            if img_id == 0:
                results[name][t]["image"] = sample
                results[name][t]["noisy"] = noisy

            # print result 
            print(
                f"    MSE  : {current_mse:.6f}"
            )
            print(
                f"    PSNR : {current_psnr:.4f}"
            )


# Visualization
# create a canva 
fig, axes = plt.subplots(
    len(scheduler_names) + 1,
    len(test_timesteps),
    figsize=(16, 12)
)

representative = images[0].to(device)

# Original
for col, t in enumerate(test_timesteps):

    axes[0, col].imshow(
        ((representative[0] + 1) / 2)
        .clamp(0, 1)
        .permute(1, 2, 0)
        .cpu()
    )

    axes[0, col].axis("off")

    axes[0, col].set_title(f"t = {t}")

    if col == 0:
        axes[0, col].set_ylabel(
            "Original",
            fontsize=12
        )


# Reconstruction
for row, scheduler in enumerate(scheduler_names):

    for col, t in enumerate(test_timesteps):

        img = results[scheduler][t]["image"]

        axes[row + 1, col].imshow(
            ((img[0] + 1) / 2)
            .clamp(0, 1)
            .permute(1, 2, 0)
            .cpu()
        )

        axes[row + 1, col].axis("off")

        if col == 0:
            axes[row + 1, col].set_ylabel(
                scheduler.capitalize(),
                fontsize=12
            )

plt.tight_layout()

plt.savefig(
    "test/results/reconstruction_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# Print table

print("\n\n===== SUMMARY =====")


for name in scheduler_names:

    print("\n", name)


    for t in test_timesteps:
        avg_mse = np.mean(results[name][t]["mse"])
        avg_psnr = np.mean(results[name][t]["psnr"])
        print(
            f"t={t}",
            f"MSE={avg_mse:.6f}",
            f"PSNR={avg_psnr:.4f}"
        )