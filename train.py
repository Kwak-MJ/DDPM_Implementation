import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.optim import Adam
import matplotlib.pyplot as plt

from Dataset import load_dataset, visualization_tensor_image, SIZE, BATCH
from UNet import SimpleUNet
from noise_scheduler import scheduler


def diffusion_loss(model, x_0, t):
    sch = scheduler()
    noisy_x, noise = sch.forward_scheduler(x_0, t)

    pred_noise = model(noisy_x, t)
    loss = F.l1_loss(pred_noise, noise)
    # Loss를 noise 사이의 오차로 간단히 만들 수 있다 (논문참고)
    # 특히 ddpm 논문의 수식 7을 보면, q(x_t-1|x_t, x_0)의 확률분포를 수학적 증명을 거쳐 나타낸 부분이 있다. 여기서 평균 수식이 x_0와 x_t 분포의 interpolation (내분점)에 해당하는 것을 증명했다.
    # 즉 x_0에서 x_t가 되기 위해 더해준 전체 noise를 구한 것처럼 보이지만, 수식적으로 이것은 x_t-1에서 x_t로 추가된 noise를 구한 것이다
    # ★★★ x_t에서 x_0까지의 noise 방향성은 제대로 사용, 하지만 그 정도를 줄여서 조금만 이동함으로써 x_t-1로 이동!

    # sampling에서도 x_t에서 이 noise를 제거해서 바로 x_0로 생성되는 것이 아니다, 반복해서 x_0까지 도달함으로써 각 step의 noise를 예측한다는 방향성을 유지한다

    # 참고로 맨 뒤에 추가되는 random noise z는 단순 다양성을 위해서이다
    # DDIM에서는 이것이 없다. 그래도 x_t에서 x_t-1로의 noise를 예측한다고 증명한다
    return loss


@torch.no_grad()
def sample_timestep(x, t, model):
    sch = scheduler()
    beta_t = sch.get_indexed_value(sch.betas, t, len(x.shape))
    sqrt_one_minus_alpha_bar_t = sch.get_indexed_value(
        sch.sqrt_one_minus_alphas_bar, t, len(x.shape)
    )
    sqrt_alpha_recip_t = sch.get_indexed_value(
        sch.sqrt_alphas_recip, t, len(x.shape))

    # Call model (current image - noise prediction)
    model_mean = sqrt_alpha_recip_t * (
        x - beta_t * model(x, t) / sqrt_one_minus_alpha_bar_t
    )
    posterior_variance_t = sch.get_indexed_value(
        sch.posterior_variance, t, len(x.shape))

    if t == 0:
        # As pointed out by Luis Pereira (see YouTube comment)
        # The t's are offset from the t's in the paper
        return model_mean
    else:
        noise = torch.randn_like(x)  # 랜덤 노이즈 더해주기
        return model_mean + torch.sqrt(posterior_variance_t) * noise


@torch.no_grad()
def sample_plot_image(model, device):
    sch = scheduler()
    img = torch.randn((1, 3, SIZE, SIZE),
                      device=device)  # noise 이미지에서 시작
    fig, ax = plt.subplots(10, 10, figsize=(10, 10))
    num_images = 100
    step_size = sch.T//num_images

    for i in range(0, sch.T)[::-1]:  # 모든 step reverse process
        t = torch.full((1,), i, device=device, dtype=torch.long)
        img = sample_timestep(img, t, model)
        img = torch.clamp(img, -1.0, 1.0)
        if i % step_size == 0:
            visualization_tensor_image(
                img.detach().cpu(), ax[i // 30][(i % 30)//3])
    plt.tight_layout()
    plt.show()


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sch = scheduler()

    model = SimpleUNet()
    model = model.to(device)

    data = load_dataset()
    dataloader = DataLoader(data, batch_size=4, shuffle=True, drop_last=True)

    optimizer = Adam(model.parameters(), lr=0.001)
    epochs = 100

    for epoch in range(epochs):
        for step, batch in enumerate(dataloader):
            optimizer.zero_grad()

            t = torch.randint(0, sch.T, (BATCH, ), device=device).long()
            loss = diffusion_loss(model, batch[0], t)
            loss.backward()
            optimizer.step()

            if step == 0:
                print(f"Epoch {epoch} | step {step:03d} Loss: {loss.item()} ")
                sample_plot_image(model, device)


if __name__ == "__main__":
    train()
