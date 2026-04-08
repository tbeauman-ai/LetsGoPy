import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Encodage du plateau → tenseur ────────────────────────────────────────────

def encode_board(board):
    """
    Convertit un GoBoard en tenseur PyTorch (4, size, size).

    Plan 0 : pierres du joueur courant
    Plan 1 : pierres de l'adversaire
    Plan 2 : joueur courant (1.0 si noir, 0.0 si blanc) — plan constant
    Plan 3 : point Ko (1.0 sur la case interdite)
    """
    size = board.size
    p = board.current_player
    opp = 3 - p

    planes = np.zeros((4, size, size), dtype=np.float32)
    planes[0] = (board.board == p).astype(np.float32)
    planes[1] = (board.board == opp).astype(np.float32)
    planes[2] = np.full((size, size), 1.0 if p == 1 else 0.0, dtype=np.float32)

    if board.ko_point is not None:
        r, c = board.ko_point
        planes[3, r, c] = 1.0

    return torch.tensor(planes).unsqueeze(0)   # shape : (1, 4, size, size)


# ── Bloc résiduel ─────────────────────────────────────────────────────────────

class ResBlock(nn.Module):
    """Conv → BN → ReLU → Conv → BN + skip connection."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


# ── Réseau principal ──────────────────────────────────────────────────────────

class GoNet(nn.Module):
    """
    Réseau dual-head (policy + value) inspiré d'AlphaZero.

    - 4 blocs résiduels avec 64 filtres
    - Policy head : probabilité pour chaque coup (size*size + 1 pour le passe)
    - Value head  : estimation de victoire en [-1, +1]
    """

    def __init__(self, size=9, channels=64, res_blocks=4):
        super().__init__()
        self.size = size
        n_moves   = size * size + 1   # 81 coups + passe

        # Tronc commun
        self.stem = nn.Sequential(
            nn.Conv2d(4, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.res_tower = nn.Sequential(
            *[ResBlock(channels) for _ in range(res_blocks)]
        )

        # Policy head
        self.policy_conv = nn.Conv2d(channels, 2, 1, bias=False)
        self.policy_bn   = nn.BatchNorm2d(2)
        self.policy_fc   = nn.Linear(2 * size * size, n_moves)

        # Value head
        self.value_conv = nn.Conv2d(channels, 1, 1, bias=False)
        self.value_bn   = nn.BatchNorm2d(1)
        self.value_fc1  = nn.Linear(size * size, 64)
        self.value_fc2  = nn.Linear(64, 1)

    def forward(self, x):
        x = self.stem(x)
        x = self.res_tower(x)

        # Policy
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = p.view(p.size(0), -1)
        p = self.policy_fc(p)
        policy = F.log_softmax(p, dim=1)   # log-probas pour NLLLoss

        # Value
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))   # sortie dans [-1, +1]

        return policy, value


# ── Inférence rapide (sans gradient) ─────────────────────────────────────────

def predict(net, board):
    """
    Retourne (policy_probs, value) pour un plateau donné.
    policy_probs : tableau numpy de taille size*size+1
    value        : float dans [-1, +1]
    """
    net.eval()
    with torch.no_grad():
        x = encode_board(board)
        log_policy, value = net(x)
        policy = torch.exp(log_policy).squeeze().numpy()
        value  = value.item()
    return policy, value