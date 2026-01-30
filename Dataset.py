import torch
from torchvision import transforms, datasets
from torch.utils.data import ConcatDataset
import numpy as np

SIZE = 64
BATCH = 4


def load_dataset():
    transform = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.RandomHorizontalFlip(),
        # [0, 1] 로 scaling 됨, float32 변환, (H W C) -> (C, H, W)
        transforms.ToTensor(),
        transforms.Lambda(lambda t: (t*2) - 1)  # Scaling between [-1,1]
    ])

    train = datasets.Flowers102(
        root=".", split="train", transform=transform, download=False)

    test = datasets.Flowers102(
        root=".", split="test", transform=transform, download=True)

    return ConcatDataset([train, test])


def visualization_tensor_image(img, axis):
    reverse_transform = transforms.Compose([
        transforms.Lambda(lambda t: (t+1) / 2),
        transforms.Lambda(lambda t: t.permute(1, 2, 0)),
        transforms.Lambda(lambda t: t*255.),
        transforms.Lambda(lambda t: t.numpy().astype(np.uint8)),
        transforms.ToPILImage()
    ])

    img = img[0, :, :, :]
    axis.imshow(reverse_transform(img))
