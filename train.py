"""
train.py — Boucle d'entraînement AlphaZero-style

Usage :
    python3 train.py

Paramètres clés à ajuster selon ta machine :
    GAMES_PER_ITER  : parties générées par itération (plus = meilleur, plus lent)
    SIMULATIONS     : simulations MCTS par coup (idem)
    ITERATIONS      : nombre de cycles self-play → entraînement
"""

import os
import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random

from network  import GoNet
from selfplay import self_play_game


# ── Hyperparamètres ───────────────────────────────────────────────────────────

ITERATIONS     = 20       # cycles self-play → entraînement
GAMES_PER_ITER = 5       # parties générées par itération
SIMULATIONS    = 25       # simulations MCTS par coup (↑ = meilleur, ↓ = rapide)
BATCH_SIZE     = 64
EPOCHS         = 5        # passes d'entraînement sur le buffer par itération
LR             = 1e-3
BUFFER_SIZE    = 5000     # taille max du replay buffer
CHECKPOINT_DIR = "checkpoints"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ── Perte combinée policy + value ─────────────────────────────────────────────

def loss_fn(log_policy, value, target_pi, target_v):
    """
    policy loss : cross-entropie entre la policy du réseau et celle du MCTS
    value loss  : MSE entre la value prédite et le résultat réel
    """
    policy_loss = -torch.sum(target_pi * log_policy, dim=1).mean()
    value_loss  = F.mse_loss(value.squeeze(), target_v)
    return policy_loss + value_loss


# ── Entraînement sur le buffer ────────────────────────────────────────────────

def train_on_buffer(net, optimizer, buffer):
    net.train()
    total_loss = 0.0
    n_batches  = 0

    for _ in range(EPOCHS):
        random.shuffle(buffer)
        for i in range(0, len(buffer) - BATCH_SIZE, BATCH_SIZE):
            batch = buffer[i:i + BATCH_SIZE]
            states, pis, results = zip(*batch)

            x  = torch.stack(states)
            pi = torch.tensor(np.array(pis),    dtype=torch.float32)
            v  = torch.tensor(np.array(results), dtype=torch.float32)

            optimizer.zero_grad()
            log_policy, value = net(x)
            loss = loss_fn(log_policy, value, pi, v)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

    avg = total_loss / max(n_batches, 1)
    return avg


# ── Boucle principale ─────────────────────────────────────────────────────────

def main():
    net       = GoNet(size=9, channels=64, res_blocks=4)
    optimizer = optim.Adam(net.parameters(), lr=LR, weight_decay=1e-4)
    buffer    = []

    print("Démarrage de l'entraînement AlphaZero-style")
    print(f"  {ITERATIONS} itérations × {GAMES_PER_ITER} parties × {SIMULATIONS} sims/coup\n")

    for iteration in range(1, ITERATIONS + 1):
        print(f"── Itération {iteration}/{ITERATIONS} ──")

        # 1. Self-play : générer des données
        print(f"  Self-play ({GAMES_PER_ITER} parties)...")
        new_examples = []
        for g in range(1, GAMES_PER_ITER + 1):
            examples = self_play_game(net, simulations=SIMULATIONS)
            new_examples.extend(examples)
            print(f"    partie {g}/{GAMES_PER_ITER} → {len(examples)} positions")

        # 2. Mise à jour du replay buffer
        buffer.extend(new_examples)
        if len(buffer) > BUFFER_SIZE:
            buffer = buffer[-BUFFER_SIZE:]   # garder les plus récentes
        print(f"  Buffer : {len(buffer)} positions")

        # 3. Entraînement
        if len(buffer) >= BATCH_SIZE:
            print("  Entraînement...")
            avg_loss = train_on_buffer(net, optimizer, buffer)
            print(f"  Loss moyenne : {avg_loss:.4f}")
        else:
            print("  Pas assez de données, on attend la prochaine itération.")

        # 4. Sauvegarde du checkpoint
        path = os.path.join(CHECKPOINT_DIR, f"gonet_iter{iteration:03d}.pt")
        torch.save({
            'iteration': iteration,
            'model_state_dict': net.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, path)
        print(f"  Checkpoint sauvegardé : {path}\n")

    print("Entraînement terminé.")
    torch.save(net.state_dict(), "gonet_final.pt")
    print("Modèle final sauvegardé : gonet_final.pt")


if __name__ == '__main__':
    main()
