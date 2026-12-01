#dataset loading for mnist and fashion-mnist

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA_ROOT = "data"

DATASETS = {
    "mnist": datasets.MNIST,
    "fashionmnist": datasets.FashionMNIST,
}

FASHION_CLASSES = [
    "t-shirt", "trouser", "pullover", "dress", "coat",
    "sandal", "shirt", "sneaker", "bag", "ankle-boot",
]


def get_loaders(dataset="mnist", batch_size=128):
    #train and test loaders for the chosen dataset
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset}, pick from {list(DATASETS)}")

    tfm = transforms.ToTensor()  # pixels to [0,1]
    cls = DATASETS[dataset]

    train = cls(DATA_ROOT, train=True, download=True, transform=tfm)
    test = cls(DATA_ROOT, train=False, download=True, transform=tfm)

    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def class_names(dataset):
    if dataset == "fashionmnist":
        return FASHION_CLASSES
    return [str(d) for d in range(10)]
