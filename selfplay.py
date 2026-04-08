import math
import random
import numpy as np
from copy import deepcopy

from network import predict, encode_board


C_PUCT      = 1.4
TEMP_MOVES  = 12    # nombre de coups où on joue "chaud" (exploration)


# ── Nœud MCTS guidé par le réseau ────────────────────────────────────────────

class NNode:
    """Nœud MCTS avec prior issu du réseau de neurones."""

    def __init__(self, board, prior=1.0, parent=None, move=None):
        self.board   = board
        self.prior   = prior    # probabilité donnée par la policy head
        self.parent  = parent
        self.move    = move

        self.wins    = 0.0
        self.visits  = 0

        self.children = {}      # move → NNode

    def is_leaf(self):
        return len(self.children) == 0

    def ucb(self):
        """PUCT : exploitation + exploration pondérée par le prior."""
        if self.visits == 0:
            q = 0.0
        else:
            q = self.wins / self.visits
        u = C_PUCT * self.prior * math.sqrt(self.parent.visits) / (1 + self.visits)
        return q + u

    def best_child(self):
        return max(self.children.values(), key=lambda n: n.ucb())

    def select_leaf(self):
        node = self
        while not node.is_leaf():
            node = node.best_child()
        return node

    def expand(self, policy_probs, legal_moves, size):
        """
        Crée les enfants avec leurs priors issus du réseau.
        policy_probs : tableau numpy (size*size+1,)
        """
        for move in legal_moves:
            r, c  = move
            idx   = r * size + c
            prior = float(policy_probs[idx])
            child_board = deepcopy(self.board)
            child_board.play(r, c)
            self.children[move] = NNode(child_board, prior=prior,
                                        parent=self, move=move)

        # Coup passe
        pass_prior = float(policy_probs[-1])
        pass_board = deepcopy(self.board)
        pass_board.pass_turn()
        self.children['pass'] = NNode(pass_board, prior=pass_prior,
                                      parent=self, move='pass')

    def backpropagate(self, value):
        node, v = self, value
        while node is not None:
            node.visits += 1
            node.wins   += v
            node = node.parent
            v    = -v


# ── MCTS guidé par réseau ─────────────────────────────────────────────────────

def neural_mcts(board, net, simulations=100):
    """
    Lance `simulations` itérations de MCTS guidé par `net`.
    Retourne la distribution de visites sur les coups (policy cible).
    """
    root = NNode(deepcopy(board))

    # Expansion initiale de la racine
    policy, _ = predict(net, board)
    legal      = board.legal_moves()
    root.expand(policy, legal, board.size)

    for _ in range(simulations):
        leaf = root.select_leaf()

        if leaf.board.consecutive_passes >= 2:
            # Partie terminée : évaluer directement
            t      = leaf.board.score_territory()
            sn     = t[1] + leaf.board.captures[1]
            sb     = t[2] + leaf.board.captures[2] + 6.5
            value  = 1.0 if sn > sb else -1.0
            # Adapter au joueur courant du nœud
            if leaf.board.current_player == 2:
                value = -value
        else:
            # Expansion + évaluation par le réseau
            policy_leaf, value = predict(net, leaf.board)
            legal_leaf         = leaf.board.legal_moves()
            leaf.expand(policy_leaf, legal_leaf, leaf.board.size)

        leaf.backpropagate(value)

    # Distribution de visites → policy cible pour l'entraînement
    size    = board.size
    pi      = np.zeros(size * size + 1, dtype=np.float32)
    total   = sum(n.visits for n in root.children.values())

    if total > 0:
        for move, node in root.children.items():
            if move == 'pass':
                pi[-1] = node.visits / total
            else:
                r, c      = move
                pi[r*size+c] = node.visits / total

    return pi, root


def pick_move(pi, board, move_num):
    """
    Choisit un coup depuis la distribution pi.
    move_num < TEMP_MOVES : tirage stochastique (exploration)
    move_num >= TEMP_MOVES : coup le plus visité (exploitation)
    """
    size = board.size
    if move_num < TEMP_MOVES:
        idx = np.random.choice(len(pi), p=pi / pi.sum())
    else:
        idx = int(np.argmax(pi))

    if idx == size * size:
        return 'pass'
    return (idx // size, idx % size)


# ── Génération d'une partie par self-play ─────────────────────────────────────

def self_play_game(net, simulations=100):
    """
    Joue une partie complète en self-play.
    Retourne une liste de (encoded_board, pi, result)
    où result est +1 si le joueur courant a gagné, -1 sinon.
    """
    from board import GoBoard

    game    = GoBoard(size=9)
    history = []   # (tenseur_plateau, pi, joueur)
    move_num = 0

    while game.consecutive_passes < 2 and move_num < 300:
        pi, root = neural_mcts(game, net, simulations)
        move     = pick_move(pi, game, move_num)

        # Sauvegarder l'état avant de jouer
        from network import encode_board
        state = encode_board(game).squeeze(0)   # (4, 9, 9)
        history.append((state, pi, game.current_player))

        if move == 'pass':
            game.pass_turn()
        else:
            game.play(*move)
        move_num += 1

    # Résultat final
    t      = game.score_territory()
    sn     = t[1] + game.captures[1]
    sb     = t[2] + game.captures[2] + 6.5
    winner = 1 if sn > sb else 2

    # Convertir en exemples d'entraînement
    examples = []
    for state, pi, player in history:
        result = 1.0 if player == winner else -1.0
        examples.append((state, pi, result))

    return examples
