import random
import torch
import os

from network  import GoNet, predict
from selfplay import neural_mcts, pick_move


# ── Bot aléatoire (Phase 1) ───────────────────────────────────────────────────

def bot_random(board):
    moves = board.legal_moves()
    return random.choice(moves) if moves else None


# ── Bot MCTS pur (Phase 2) ────────────────────────────────────────────────────

def bot_mcts(board, simulations=300):
    from mcts import MCTS
    tree = MCTS(board, simulations)
    return tree.best_move()


# ── Bot neuronal (Phase 3) ────────────────────────────────────────────────────

_net = None

def _load_net(path="gonet_final.pt"):
    """Charge le réseau une seule fois en mémoire."""
    global _net
    if _net is None:
        _net = GoNet(size=9, channels=64, res_blocks=4)
        if os.path.exists(path):
            _net.load_state_dict(torch.load(path, map_location='cpu'))
            print(f"[bot] Réseau chargé depuis {path}")
        else:
            print("[bot] Aucun modèle trouvé, le bot joue avec un réseau non entraîné.")
    return _net


def bot_neural(board, simulations=100, model_path="gonet_final.pt"):
    """
    Bot Phase 3 : MCTS guidé par le réseau de neurones.
    Remplace bot_random dans main.py une fois gonet_final.pt généré.
    """
    net   = _load_net(model_path)
    pi, _ = neural_mcts(board, net, simulations)
    move  = pick_move(pi, board, move_num=999)   # greedy en match

    if move == 'pass':
        return None
    return move
