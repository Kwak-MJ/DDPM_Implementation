import torch
import torchvision
import matplotlib.pyplot as plt

import os

num_s = 20
row = 5
col = num_s // row


def visualization(dataset, num_samples=20, row=5):
    fig, ax = plt.subplots(row, num_samples//row, figsize=(12, 15))

    for i, axis in enumerate(ax.flat):
        axis.imshow(dataset[i][0])
        axis.axis("off")

    plt.tight_layout()
    plt.show()


data = torchvision.datasets.Flowers102(root=".", download=False)
visualization(data)
