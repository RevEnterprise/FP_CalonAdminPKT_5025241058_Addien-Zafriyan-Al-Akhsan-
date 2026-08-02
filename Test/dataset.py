import torch
import torchvision
import torchvision.transforms as transforms

# Get image start!
def get_images(num_images=10,seed=42):

    # Transform Pipeline 
    transform = transforms.Compose([
        # image resize 64 x 64, format PIL image to Tensor PyTorch 
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        # normalize from 0 - 1 into -1 - 1
        transforms.Normalize(
            [0.5],
            [0.5]
        )
    ])

    # CIFAR-10 dataset object
    dataset = torchvision.datasets.CIFAR10(
        # Using test set, not download, transform pipeline
        root="./test/data",
        train=False,
        download=False, 
        transform=transform
    )

    # random number generator PyTorch using 42. 
    generator = torch.Generator().manual_seed(seed)

    # create a series of random unique number, take 10
    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:num_images]

    # variable to store imahe
    images = []

    # for every index that has been randomly pick
    for idx in indices:

        # Take data (image, label), label not important
        image, _ = dataset[idx]

        # Put in variable
        images.append(
            image.unsqueeze(0)
        )
    # Give back image and list of 10 random unique number
    return images, indices