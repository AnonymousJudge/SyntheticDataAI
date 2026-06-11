# parts of this code where generated using ai

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import os
import pandas
import csv


# ------------------------------
# Utilities: sinusoidal embedding
# ------------------------------
def sinusoidal_embedding(timesteps, dim):
    """
    timesteps: (B,) long tensor
    returns: (B, dim) float tensor
    """
    device = timesteps.device
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=device).float() / half)
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb  # (B, dim)


class EMA:
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        # Initialize shadow weights
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        """Update EMA weights after each training step"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        """Apply EMA weights to the model (for evaluation / sampling)"""
        self.backup = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self):
        """Restore original model weights after sampling"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.backup[name])
        self.backup = {}


# Conv Block mit Time Conditioning
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.norm = nn.GroupNorm(4, out_ch)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

        self.time_mlp = nn.Linear(time_dim, out_ch)

    def forward(self, x, t_emb):
        h = self.conv(x)
        h = self.norm(h)

        # Time embedding additiv
        time_bias = self.time_mlp(t_emb).unsqueeze(-1)
        h = h + time_bias

        h = self.act(h)
        return self.dropout(h)


class CondUNet1D(nn.Module):
    def __init__(
        self,
        in_channels=52,
        seq_length=120,
        base_channels=64,
        time_dim=64
    ):
        super().__init__()

        self.in_channels = in_channels
        self.seq_length = seq_length
        self.time_dim = time_dim

        cond_channels = in_channels
        total_in = in_channels + cond_channels

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim)
        )

        # Encoder
        self.enc1 = ConvBlock(total_in, base_channels, time_dim)
        self.enc2 = ConvBlock(base_channels, base_channels * 2, time_dim)

        # Bottleneck
        self.down = nn.Conv1d(base_channels * 2, base_channels * 2, 4, stride=2, padding=1)
        self.mid = ConvBlock(base_channels * 2, base_channels * 2, time_dim)
        self.up = nn.ConvTranspose1d(base_channels * 2, base_channels * 2, 4, stride=2, padding=1)

        # Decoder
        self.dec1 = ConvBlock(base_channels * 4, base_channels, time_dim)

        self.out = nn.Conv1d(base_channels, in_channels, 1)

    def forward(self, x, t, cond):

        # concat conditioning
        x = torch.cat([x, cond], dim=1)  # (B,104,120)

        t_emb = sinusoidal_embedding(t, self.time_dim)
        t_emb = self.time_mlp(t_emb)

        e1 = self.enc1(x, t_emb)
        e2 = self.enc2(e1, t_emb)

        d = self.down(e2)

        m = self.mid(d, t_emb)

        u = self.up(m)

        u = torch.cat([u, e2], dim=1)

        d1 = self.dec1(u, t_emb)

        return self.out(d1)


def cosine_beta_schedule(T, s=0.008):
    steps = T + 1
    x = torch.linspace(0, T, steps)
    alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)


# Denoising Diffusion Probabilistic Model
class DDPM:
    def __init__(self, model: nn.Module, T=1000, device='cpu'):
        self.model = model
        self.T = T
        self.device = device
        betas = cosine_beta_schedule(T).to(device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0], device=device), alphas_cumprod[:-1]]
        )
        self.register = {
            'betas': betas,
            'alphas': alphas,
            'alphas_cumprod': alphas_cumprod,
            'sqrt_alphas_cumprod': torch.sqrt(alphas_cumprod),
            'sqrt_recip_alphas_cumprod': torch.sqrt(1.0 / alphas_cumprod),
            'sqrt_one_minus_alphas_cumprod': torch.sqrt(1 - alphas_cumprod),
            'posterior_variance': betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        }

    def q_sample(self, x0, t, noise=None):
        """Add noise to x0 at timestep t (training)"""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_acp = self.register['sqrt_alphas_cumprod'][t].view(-1, 1, 1)
        sqrt_1m_acp = self.register['sqrt_one_minus_alphas_cumprod'][t].view(-1, 1, 1)
        return sqrt_acp * x0 + sqrt_1m_acp * noise

    @torch.no_grad()
    def p_sample(self, x_t, t, cond):
        """Single reverse step given x_t at timestep t"""
        betas = self.register['betas']
        alphas = self.register['alphas']
        alphas_cumprod = self.register['alphas_cumprod']
        model_out = self.model(x_t, t, cond)  # predicted noise
        # predict x0
        sqrt_one_minus_acp_t = self.register['sqrt_one_minus_alphas_cumprod'][t].view(-1, 1, 1)
        sqrt_recip_acp_t = self.register['sqrt_recip_alphas_cumprod'][t].view(-1, 1, 1)
        x0_pred = (x_t - sqrt_one_minus_acp_t * model_out) * sqrt_recip_acp_t
        x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

        # compute posterior mean (simplified DDPM formula)
        if (t == 0).all():
            return x0_pred  # final step
        beta_t = betas[t]
        alpha_t = alphas[t]
        alpha_cumprod_t = alphas_cumprod[t]
        alpha_cumprod_prev = torch.where(
            t > 0,
            alphas_cumprod[t - 1],
            torch.ones_like(alpha_cumprod_t)
        )
        posterior_var = beta_t * (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod_t)
        coef1 = beta_t * torch.sqrt(alpha_cumprod_prev) / (1.0 - alpha_cumprod_t)
        coef2 = (1.0 - alpha_cumprod_prev) * torch.sqrt(alpha_t) / (1.0 - alpha_cumprod_t)
        coef1 = coef1.view(-1, 1, 1)
        coef2 = coef2.view(-1, 1, 1)
        posterior_var = posterior_var.view(-1, 1, 1)
        mean = coef1 * x0_pred + coef2 * x_t
        noise = torch.randn_like(x_t)
        return mean + torch.sqrt(posterior_var) * noise

    @torch.no_grad()
    def sample(self, cond, hole_ratio, x_t=None, shape=None):
        """
        x_t: (B, D) tensor to modify if None -> random
        cond: (B, D_cond) conditioning source vectors
        returns: generated samples (B, D)
        """
        B = cond.shape[0]
        device = self.device
        if shape is None:
            shape = (B, self.model.in_channels, self.model.seq_length)
        if x_t is None:
            x_t = torch.randn(shape, device=device)  # type: ignore
        mask = create_mask(B, T=self.model.seq_length, hole_ratio=hole_ratio, device=device)  # type: ignore
        cond_masked = cond * mask
        for tstep in reversed(range(self.T)):
            t = torch.full((B,), tstep, dtype=torch.long, device=device)
            x_t = self.p_sample(x_t, t, cond_masked)
            x_t = mask * cond_masked + (1 - mask) * x_t
        return x_t


# ------------------------------
# Training step skeleton
# ------------------------------
def training_step(ddpm: DDPM, current_epoch, num_epochs, x0, optimizer, start_ratio, end_ratio):
    """
    x0: target (B, D)
    cond: source (B, D_cond) conditioning vector
    """
    device = ddpm.device
    B = x0.shape[0]
    t = torch.randint(0, ddpm.T, (B,), device=device, dtype=torch.long)
    noise = torch.randn_like(x0)

    mask = dynamic_block_mask(
        B,
        T=ddpm.model.seq_length,  # type: ignore
        start_ratio=start_ratio,
        end_ratio=end_ratio,
        epoch=current_epoch,
        max_epoch=num_epochs,
        device=device
    )

    x_noisy = ddpm.q_sample(x0, t, noise=noise)

    # keep visible region fixed
    cond = x0 * mask
    x_t = cond + (1 - mask) * x_noisy

    pred_noise = ddpm.model(x_t, t, cond)
    masked_pred = pred_noise * (1 - mask)
    masked_noise = noise * (1 - mask)

    loss = F.mse_loss(masked_pred, masked_noise, reduction='sum')
    num_masked = (1 - mask).sum() * x0.shape[1]  # multiply by channels
    loss = loss / (num_masked + 1e-8)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(ddpm.model.parameters(), 1.0)
    optimizer.step()
    return loss.item()


class CSVDataset(torch.utils.data.Dataset):
    def __init__(self, data_path):
        self.paths = []
        for root, _, files in os.walk(data_path):
            for file in files:
                if file.endswith(".csv"):
                    self.paths.append(os.path.join(root, file))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        df = pandas.read_csv(self.paths[idx]).fillna(0)
        x = torch.from_numpy(df.values).float()  # (120, 52)
        x = x.permute(1, 0)  # → (52, 120)
        x = x * 2.0 - 1.0
        return x


def dynamic_block_mask(
    B,
    T=120,
    start_ratio=0,
    end_ratio=1,
    epoch=0,
    max_epoch=2000,
    min_block_size=5,
    max_block_size=15,
    device='cpu'
):
    """
    Creates dynamic contiguous block mask.
    """

    hole_ratio = start_ratio + (end_ratio - start_ratio) * (epoch / max_epoch)
    hole_ratio = min(max(hole_ratio, start_ratio), end_ratio)

    mask = torch.ones(B, 1, T, device=device)
    total_holes = max(1, int(T * hole_ratio))

    for b in range(B):

        remaining = total_holes

        while remaining > 0:

            block_size = torch.randint(
                low=min(min_block_size, remaining),  # type: ignore
                high=min(max_block_size, remaining) + 1,
                size=(1,)
            ).item()  # type: ignore

            start = torch.randint(0, T - block_size + 1, (1,)).item()

            mask[b, 0, start:start + block_size] = 0.0

            remaining -= block_size

    return mask


def create_mask(B, T=120, hole_ratio=0.6, device='cpu'):
    mask = torch.ones(B, 1, T, device=device)  # start fully visible

    num_holes = max(1, int(T * hole_ratio))

    for b in range(B):
        holes = torch.randperm(T)[:num_holes]  # choose random positions
        mask[b, 0, holes] = 0.0  # mask them

    return mask


def save_checkpoint(path, model, ema, optimizer, epoch):
    torch.save({
        'model_state_dict': model.state_dict(),
        'ema_shadow': ema.shadow,
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch
    }, path)


def load_checkpoint(path, model, ema, optimizer=None):
    checkpoint = torch.load(path)

    model.load_state_dict(checkpoint['model_state_dict'])
    ema.shadow = checkpoint['ema_shadow']

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return checkpoint['epoch']


###################

IN_CHANNELS = 52
SEQ_LENGTH = 120

BASE_CHANNELS = 64
TIME_DIM = 64
DIFFUSION_STEPS = 300
LEARNRATE = 1e-4
WEIGHT_DECAY = 1e-2
EPOCHS = 30000
BATCH_SIZE = 20

START_MASK = 0.5
END_MASK = 0.5

MIN_BLOCK = 5
MAX_BLOCK = 15

EMA_DECAY = 0.9999
EMA_START = 5000

LOG_INTERVAL = 100
SAVE_INTERVAL = 500

FILES_TO_SAMPLE = 100
HOLE_RATIO = 0.5

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = CondUNet1D(
    in_channels=IN_CHANNELS,
    seq_length=SEQ_LENGTH,
    base_channels=BASE_CHANNELS,
    time_dim=TIME_DIM
).to(device)
ema = EMA(model, decay=EMA_DECAY)
ddpm = DDPM(model, T=DIFFUSION_STEPS, device=device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNRATE,
    weight_decay=WEIGHT_DECAY
)
data_path = "data_storage/train_data"
save_path = "data_storage/gen_data"

dataset = CSVDataset(data_path)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)


##################

loss_log_path = "data_storage/loss_log.csv"
loss_list = []
# Write header once

start_epoch = 0
if os.path.exists("data_storage/model/model_checkpoint.pt"):
    start_epoch = load_checkpoint(
        "data_storage/model/model_checkpoint.pt",
        model,
        ema,
        # optimizer
    )
    print(f"Resuming from epoch {start_epoch}")

for epoch in range(start_epoch, EPOCHS):
    av_loss = 0.0
    for x0 in loader:
        x0 = x0.to(device)

        loss = training_step(ddpm, epoch, EPOCHS, x0, optimizer, START_MASK, END_MASK)
        if epoch > EMA_START:
            ema.update()
        av_loss += loss

    av_loss /= len(loader)
    if (epoch + 1) % LOG_INTERVAL == 0:
        print(f"Epoch {epoch+1}/{EPOCHS} | Avg Loss: {av_loss:.4f}")
    if (epoch + 1) % SAVE_INTERVAL == 0:
        save_checkpoint(
            "data_storage/model/model_checkpoint.pt",
            model,
            ema,
            optimizer,
            epoch
        )
    loss_list.append(av_loss)

with open(loss_log_path, "a", newline="") as f:
    writer = csv.writer(f)
    for lo in loss_list:
        writer.writerow([lo])


# sample
cond_t = torch.zeros(
    FILES_TO_SAMPLE,
    model.in_channels,
    model.seq_length,
    device=device
)

cond_loader = DataLoader(dataset, batch_size=1, shuffle=False)
for i, x0 in enumerate(cond_loader):
    if i >= FILES_TO_SAMPLE:
        break
    x0 = x0.to(device)
    cond_t[i] = x0

ema.apply_shadow()
samples = ddpm.sample(cond=cond_t, hole_ratio=HOLE_RATIO)
ema.restore()

samples = (samples + 1.0) / 2.0
samples = samples.clip(0, 1)
samples = samples.cpu().numpy()

cond_t = (cond_t + 1.0) / 2.0
cond_t = cond_t.clip(0, 1)
cond_t = cond_t.cpu().numpy()

for i in range(FILES_TO_SAMPLE):
    df = pandas.DataFrame(samples[i].transpose(1, 0))
    df.to_csv(
        os.path.join(save_path, f"e30k_lr4_m05_seg{i+1}.csv"),
        index=False,
        header=False
    )
    # df = pandas.DataFrame(cond_t[i].transpose(1, 0))
    # df.to_csv(
    #     os.path.join(save_path, f"original_{i+1}.csv"),
    #     index=False,
    #     header=False
    # )
