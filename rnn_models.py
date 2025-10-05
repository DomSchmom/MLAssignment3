import math
from dataclasses import dataclass
from typing import Optional, Tuple, Literal

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

Device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loader(X, y, batch_size=64, shuffle=False):

    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    ds = TensorDataset(X, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

def init_orthogonal(module: nn.Linear, gain=1.0):
    nn.init.orthogonal_(module.weight, gain=gain)
    if module.bias is not None:
        nn.init.zeros_(module.bias)

class SimpleEncoder(nn.Module):

    def __init__(self, D: int, H: int, nonlinearity: Literal["tanh","relu"]="tanh", dropout: float = 0.0):
        super().__init__()
        self.W_xh = nn.Linear(D, H, bias=True)
        self.W_hh = nn.Linear(H, H, bias=False)
        self.phi   = nn.Tanh() if nonlinearity=="tanh" else nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        init_orthogonal(self.W_xh, gain=nn.init.calculate_gain(nonlinearity))
        init_orthogonal(self.W_hh, gain=nn.init.calculate_gain(nonlinearity))

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        B, L, D = x.shape
        h = torch.zeros(B, self.W_hh.out_features, device=x.device)
        for t in range(L):
            h = self.phi(self.W_xh(self.dropout(x[:, t, :])) + self.W_hh(h))
        return h

class ElmanDecoder(nn.Module):

    def __init__(self, H_hidden: int, H_out: int, nonlinearity="tanh"):
        super().__init__()
        self.W_hh = nn.Linear(H_hidden, H_hidden, bias=False)
        self.phi  = nn.Tanh() if nonlinearity=="tanh" else nn.ReLU()
        self.W_hy = nn.Linear(H_hidden, 1, bias=True)  # univariate y_t
        init_orthogonal(self.W_hh, gain=nn.init.calculate_gain(nonlinearity))
        init_orthogonal(self.W_hy, gain=1.0)
        self.H_out = H_out

    def forward(self, hL: torch.Tensor) -> torch.Tensor:

        h = hL
        outs = []
        for _ in range(self.H_out):
            h = self.phi(self.W_hh(h))
            y = self.W_hy(h)             # [B,1]
            outs.append(y)
        return torch.cat(outs, dim=1)     # [B, H_out]


class JordanDecoder(nn.Module):

    def __init__(self, H_hidden: int, nonlinearity="tanh"):
        super().__init__()
        self.W_hh = nn.Linear(H_hidden, H_hidden, bias=False)
        self.W_yh = nn.Linear(1, H_hidden, bias=False)
        self.phi  = nn.Tanh() if nonlinearity=="tanh" else nn.ReLU()
        self.W_hy = nn.Linear(H_hidden, 1, bias=True)
        init_orthogonal(self.W_hh, gain=nn.init.calculate_gain(nonlinearity))
        init_orthogonal(self.W_yh, gain=nn.init.calculate_gain(nonlinearity))
        init_orthogonal(self.W_hy, gain=1.0)

    def forward(self, hL: torch.Tensor, H_out: int,
                y0: torch.Tensor,
                teacher_forcing_ratio: float = 1.0,
                y_true: Optional[torch.Tensor] = None) -> torch.Tensor:

        B = hL.size(0)
        h = hL
        y_prev = y0
        outs = []
        for t in range(H_out):
            h = self.phi(self.W_hh(h) + self.W_yh(y_prev))
            y = self.W_hy(h)                     # [B,1]
            outs.append(y)
            if (self.training and y_true is not None
                and torch.rand(1, device=h.device).item() < teacher_forcing_ratio):
                y_prev = y_true[:, t:t+1]        # teacher forcing
            else:
                y_prev = y                        # free-running
        return torch.cat(outs, dim=1)             # [B, H_out]


class MultiRecurrentDecoder(nn.Module):

    def __init__(self, H_hidden: int, nonlinearity="tanh"):
        super().__init__()
        self.W_hh = nn.Linear(H_hidden, H_hidden, bias=False)
        self.W_yh = nn.Linear(1, H_hidden, bias=False)
        self.phi  = nn.Tanh() if nonlinearity=="tanh" else nn.ReLU()
        self.W_hy = nn.Linear(H_hidden, 1, bias=True)
        init_orthogonal(self.W_hh, gain=nn.init.calculate_gain(nonlinearity))
        init_orthogonal(self.W_yh, gain=nn.init.calculate_gain(nonlinearity))
        init_orthogonal(self.W_hy, gain=1.0)

    def forward(self, hL: torch.Tensor, H_out: int,
                y0: torch.Tensor,
                teacher_forcing_ratio: float = 1.0,
                y_true: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = hL.size(0)
        h = hL
        y_prev = y0
        outs = []
        for t in range(H_out):
            h = self.phi(self.W_hh(h) + self.W_yh(y_prev))
            y = self.W_hy(h)
            outs.append(y)
            if (self.training and y_true is not None
                and torch.rand(1, device=h.device).item() < teacher_forcing_ratio):
                y_prev = y_true[:, t:t+1]
            else:
                y_prev = y
        return torch.cat(outs, dim=1)


class ElmanRNN(nn.Module):

    def __init__(self, D: int, H_hidden: int, H_out: int, nonlinearity="tanh", dropout: float = 0.0):
        super().__init__()
        self.encoder = SimpleEncoder(D, H_hidden, nonlinearity, dropout=dropout)
        self.decoder = ElmanDecoder(H_hidden, H_out, nonlinearity)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hL = self.encoder(x)          # [B, H_hidden]
        y  = self.decoder(hL)         # [B, H_out]
        return y


class JordanRNN(nn.Module):

    def __init__(self, D: int, H_hidden: int, nonlinearity="tanh", dropout: float = 0.0):
        super().__init__()
        self.encoder = SimpleEncoder(D, H_hidden, nonlinearity, dropout=dropout)
        self.decoder = JordanDecoder(H_hidden, nonlinearity)

    def forward(self, x: torch.Tensor, H_out: int, y0: torch.Tensor,
                teacher_forcing_ratio: float = 1.0,
                y_true: Optional[torch.Tensor] = None) -> torch.Tensor:
        hL = self.encoder(x)
        return self.decoder(hL, H_out, y0, teacher_forcing_ratio, y_true)


class MultiRecurrentRNN(nn.Module):

    def __init__(self, D: int, H_hidden: int, nonlinearity="tanh", dropout: float = 0.0):
        super().__init__()
        self.encoder = SimpleEncoder(D, H_hidden, nonlinearity, dropout=dropout)
        self.decoder = MultiRecurrentDecoder(H_hidden, nonlinearity)

    def forward(self, x: torch.Tensor, H_out: int, y0: torch.Tensor,
                teacher_forcing_ratio: float = 1.0,
                y_true: Optional[torch.Tensor] = None) -> torch.Tensor:
        hL = self.encoder(x)
        return self.decoder(hL, H_out, y0, teacher_forcing_ratio, y_true)


LossType = Literal["mse","mae","huber"]

def make_loss(loss: LossType):
    if loss == "mse":
        return nn.MSELoss()
    if loss == "mae":
        return nn.L1Loss()
    if loss == "huber":
        return nn.HuberLoss(delta=1.0)
    raise ValueError("loss must be 'mse' | 'mae' | 'huber'")

@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 50
    grad_clip: float = 1.0
    teacher_forcing: float = 1.0
    loss: LossType = "mse"
    dropout: float = 0.0

def _last_y_from_inputs(X_batch: torch.Tensor, target_col: Optional[int]) -> torch.Tensor:

    B = X_batch.size(0)
    if target_col is None:
        return torch.zeros(B, 1, device=X_batch.device)
    y0 = X_batch[:, -1, target_col].unsqueeze(1)
    return y0

def train_epoch(model, opt, loss_fn, loader, cfg: TrainConfig, H_out: int, target_col_for_y0: Optional[int]):
    model.train()
    total = 0.0
    for X, Y in loader:
        X = X.to(Device); Y = Y.to(Device)
        opt.zero_grad()
        if isinstance(model, ElmanRNN):
            Yhat = model(X)
        else:
            y0 = _last_y_from_inputs(X, target_col_for_y0)
            Yhat = model(X, H_out=H_out, y0=y0, teacher_forcing_ratio=cfg.teacher_forcing, y_true=Y)
        loss = loss_fn(Yhat, Y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
        opt.step()
        total += loss.item() * X.size(0)
    return total / len(loader.dataset)

@torch.no_grad()
def eval_epoch(model, loss_fn, loader, H_out: int, target_col_for_y0: Optional[int]):
    model.eval()
    total = 0.0
    for X, Y in loader:
        X = X.to(Device); Y = Y.to(Device)
        if isinstance(model, ElmanRNN):
            Yhat = model(X)
        else:
            y0 = _last_y_from_inputs(X, target_col_for_y0)
            Yhat = model(X, H_out=H_out, y0=y0, teacher_forcing_ratio=0.0, y_true=None)
        loss = loss_fn(Yhat, Y)
        total += loss.item() * X.size(0)
    return total / len(loader.dataset)

def fit_model(model, Xtr, ytr, Xva, yva, H_out: int,
              target_col_for_y0: Optional[int],
              cfg: TrainConfig):
    model.to(Device)
    train_loader = make_loader(Xtr, ytr, batch_size=64, shuffle=True)
    val_loader   = make_loader(Xva, yva, batch_size=128, shuffle=False)

    loss_fn = make_loss(cfg.loss)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)

    best_state = None
    best_val = math.inf
    train_loss_history, val_loss_history = [], []

    for epoch in range(1, cfg.epochs + 1):
        tr_loss = train_epoch(model, opt, loss_fn, train_loader, cfg, H_out, target_col_for_y0)
        va_loss = eval_epoch(model, loss_fn, val_loader, H_out, target_col_for_y0)
        train_loss_history.append(tr_loss)
        val_loss_history.append(va_loss)
        scheduler.step(va_loss)
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[{epoch:03d}] train={tr_loss:.4f}  val={va_loss:.4f}  lr={opt.param_groups[0]['lr']:.2e}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val, train_loss_history, val_loss_history


@torch.no_grad()
def predict(model, X, H_out: int, target_col_for_y0: Optional[int]):
    model.eval()
    X = torch.as_tensor(X, dtype=torch.float32).to(Device)

    if isinstance(model, ElmanRNN):
        Yhat = model(X)
    else:
        y0 = _last_y_from_inputs(X, target_col_for_y0)
        Yhat = model(X, H_out=H_out, y0=y0, teacher_forcing_ratio=0.0, y_true=None)

    return Yhat.cpu().numpy()
