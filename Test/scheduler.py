import torch
from diffusers import DDPMScheduler

# set default 1000
def get_scheduler(name, timesteps=1000):

    # The change in β value
    # Create a DDPMSchduler with Beta schedule of "linear"
    if name == "linear":
        scheduler = DDPMScheduler(
            num_train_timesteps=timesteps,
            beta_schedule="linear"
        )

    elif name == "cosine":
    # Create a DDPMSchduler with Beta schedule of "cosine" 
        scheduler = DDPMScheduler(
            num_train_timesteps=timesteps,
            beta_schedule="squaredcos_cap_v2"
        )


    elif name == "exponential":
    # Create a DDPMSchduler with Beta schedule of "exponential", but manuaL! because there is none in the diffsers
        # Initialize beta start & end
        beta_start = 0.0001
        beta_end = 0.02
        # Mathematics, exp(linspace(log(a),log(b)))
        betas = torch.exp(
            torch.linspace(
                torch.log(torch.tensor(beta_start)),
                torch.log(torch.tensor(beta_end)),
                timesteps
            )
        )

        scheduler = DDPMScheduler(
            num_train_timesteps=timesteps,
            trained_betas=betas
        )

    # Error: Wrong name input!
    else:
        raise ValueError("Unknown scheduler")

    # Scheduler, cpming right up!
    return scheduler