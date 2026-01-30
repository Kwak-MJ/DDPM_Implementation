import torch
from torch import nn
import math


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)

        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(out_ch)
        self.bnorm2 = nn.BatchNorm2d(out_ch)
        self.ReLU = nn.ReLU(inplace=True)

    def forward(self, x, t):  # t는 sinusoidal time embedding vector
        x = self.ReLU(self.bnorm1(self.conv1(x)))

        # [batch, time_emb_dim] -> [batch, out_ch]
        time_emb = self.ReLU(self.time_mlp(t))  # [batch, out_ch]
        time_emb = time_emb[(..., ) + (None, )*2]
        x = x + time_emb  # x: [batch, out_ch, h, w]

        x = self.ReLU(self.bnorm2(self.conv2(x)))

        return x


class Downsample(nn.Module):  # h,w 1/2배 이후 double conv까지 포함
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        # avgpool로 변경하여 고주파 정보 보존도 가능함
        self.conv = nn.Conv2d(in_ch, in_ch, 4, 2, 1)
        self.bnorm = nn.BatchNorm2d(in_ch)
        self.ReLU = nn.ReLU()

        self.double_conv = DoubleConv(in_ch, out_ch, time_emb_dim)

    def forward(self, x, t):
        x = self.ReLU(self.bnorm(self.conv(x)))
        x = self.double_conv(x, t)  # in_ch -> out_ch -> out_ch (conv 2개)

        return x


class Upsample(nn.Module):  # h, w 사이즈만 2배 up, dimension 1/2배
    def __init__(self, in_ch, out_ch):
        super().__init__()

        # self.up = nn.functional.interpolation -> convTranspose2d보다 checker board artifact가 적음

        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bnorm = nn.BatchNorm2d(out_ch)
        self.ReLU = nn.ReLU()

    def forward(self, x):
        x = torch.nn.functional.interpolate(
            x, scale_factor=2.0, mode="nearest")
        x = self.ReLU(self.bnorm(self.conv(x)))

        return x

# Transformer의 positional embedding을 사용
# sin과 cos 결합? -> 1. 유일한 값, 2. 회전행렬 개념으로 네트워크가 거리 변화에 따른 임베딩 벡터에 쉽게 접근할 수 있음.
# sinusoidal 함수의 사용? -> 1. 연속성/주기성을 통해 학습에서 사용하지 않은 위치에 대해서도 대응 가능, 2. tanh, sigmoid 등과 다르게 기울기 소실되지 않음. [-1,1]의 값으로 고정해줄 수 있음, 3. 가까우면 유사한 값을 가지게 됨.
# 기존 time: [batch size]
# positional encoding 이후: [batch size, emb_dim]
# ★concat 시에 sin(i/2), cons(i/2), ... 혹은 sin(i/2), ... , cos(i/2), ... 등 다양성이 존재함. 하지만 보통 PE 뒤에 Linear layer를 함께 사용하기 때문에 상관없음
# 각 CNN layer의 dimension에 맞춰서 block에서 다시 linear layer 통과해서 dim 맞춰주기


class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, dim):  # 아마 dim=32
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device  # time이 tensor라는 근거1
        half_dim = self.dim//2  # sin, cos 각각 i
        # 굳이 torch의 computational graph로 넣을 필요 없음, math 사용
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        # time, emb 둘 다 tensor이기 때문에 error 발생 안함
        emb = time[:, None] * emb[None, :]  # time이 tensor라는 근거2
        emb = torch.cat((emb.sin(), emb.cos()), dim=1)

        return emb


class SimpleUNet(nn.Module):
    def __init__(self):
        super().__init__()
        img_ch = 3
        down_dim = (64, 128, 256, 512, 1024)
        up_dim = (1024, 512, 256, 128, 64)
        out_ch = 3  # noise_scheduler.py를 보면 noise를 이미지의 RGB 3채널에 대해 모두 더해줬기 때문, 이 noise를 찾는 것이 목적
        time_emb_dim = 32

        self.time_mlp = nn.Sequential(
            SinusoidalPositionalEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),  # dim 값을 섞어주는 중요 요소
            nn.ReLU()
        )

        # ModuleList는 수동으로 forward 짜야함
        # 하지만 중간 결과를 꺼낼 수 있기 때문에, skip connection을 위해서 좋음
        self.downs = nn.ModuleList([Downsample(
            down_dim[i], down_dim[i+1], time_emb_dim) for i in range(len(down_dim)-1)])

        self.ups = nn.ModuleList([Upsample(
            up_dim[i], up_dim[i+1]
        ) for i in range(len(up_dim)-1)])

        self.ups_double_conv = nn.ModuleList([DoubleConv(
            up_dim[i], up_dim[i+1], time_emb_dim
        ) for i in range(len(up_dim)-1)])

        self.conv_in = DoubleConv(img_ch, down_dim[0], time_emb_dim)
        self.conv_out = nn.Conv2d(up_dim[-1], out_ch, 1)

    def forward(self, x, timestep):
        time_emb = self.time_mlp(timestep)

        x = self.conv_in(x, time_emb)
        residuals = [x]

        for idx, layer in enumerate(self.downs):
            x = layer(x, time_emb)

            if idx < len(self.downs)-1:  # 마지막 feature map은 residual 안하기 때문에 제외
                residuals.append(x)

        if len(self.ups) != len(self.ups_double_conv):
            assert ValueError

        for i in range(len(self.ups)):
            x = self.ups[i](x)

            residual = residuals.pop()
            # torch.concat = torch.cat의 동일, concat이 numpy 사용자를 위한 alias
            x = torch.cat((x, residual), dim=1)
            x = self.ups_double_conv[i](x, time_emb)

        x = self.conv_out(x)

        return x
