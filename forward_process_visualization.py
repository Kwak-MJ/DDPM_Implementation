import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from Dataset import load_dataset, visualization_tensor_image, BATCH
from noise_scheduler import scheduler

data = load_dataset()
dataloader = DataLoader(data, BATCH, shuffle=True, drop_last=True)

sch = scheduler()

img = next(iter(dataloader))[0]  # 1번 배치

fig, ax1 = plt.subplots(10, 10, figsize=(10, 10))
num_images = 100
step_size = sch.T//100

for idx in range(0, sch.T, step_size):
    t = torch.Tensor([idx]).type(torch.int64)

    noisy_img, noise = sch.forward_scheduler(img, t)
    visualization_tensor_image(noisy_img, ax1[idx // 30][(idx % 30)//3])

plt.tight_layout()
plt.show()
