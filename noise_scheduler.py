import torch
import torch.nn.functional as F


class scheduler:
    def __init__(self):
        self.T = 300
        self.betas = torch.linspace(start=0.0001, end=0.02, steps=self.T)
        self.alphas = 1 - self.betas
        # torch.cumprod(): 누적곱, 요소 수는 유지하면서 전부 이전 요소들과 누적곱 해줌
        self.alphas_bar = torch.cumprod(self.alphas, dim=0)

        self.sqrt_alphas_bar = torch.sqrt(self.alphas_bar)
        self.sqrt_one_minus_alphas_bar = torch.sqrt(1 - self.alphas_bar)

        self.sqrt_alphas_recip = torch.sqrt(1.0 / self.alphas)
        self.alphas_bar_prev = F.pad(self.alphas_bar[:-1], (1, 0), value=1.0)
        self.posterior_variance = self.betas * \
            (1.0-self.alphas_bar_prev) / (1.0-self.alphas_bar)

    def get_indexed_value(self, val, t, xshape_len):
        batch_size = t.shape[0]
        out = val.gather(-1, t.cpu())
        return out.reshape(batch_size, *((1,) * (xshape_len - 1)))

    def forward_scheduler(self, x_0, t, device="cpu"):
        # alphas = 1 - betas
        # alphas_bar = cumprod(alphas, t)
        # alpha_t_bar = alphas_bar.gather(-1, t.cpu())
        # x_t = sqrt(alpha_t_bar)x_0 + sqrt(1-alpha_t_bar)I
        # x_0와 동일한 사이즈의, 가우시안 노이즈, 즉 3채널에 noise를 넣어주고 이것을 모델이 예측할 것임
        noise = torch.randn_like(x_0)

        sqrt_alpha_bar_t = self.get_indexed_value(
            self.sqrt_alphas_bar, t, len(x_0.shape))
        sqrt_one_minus_alpha_bar_t = self.get_indexed_value(
            self.sqrt_one_minus_alphas_bar, t, len(x_0.shape))

        out = sqrt_alpha_bar_t.to(device) * x_0.to(device) + \
            sqrt_one_minus_alpha_bar_t.to(device)*noise.to(device)

        return out, noise.to(device)
