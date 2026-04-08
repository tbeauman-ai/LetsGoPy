import math
import random
from copy import deepcopy


C_PUCT = 1.4   # constante d'exploration UCB — augmenter = plus exploratoire


class Node:
    """Un nœud de l'arbre MCTS = un état du plateau."""

    def __init__(self, board, move=None, parent=None):
        self.board    = board       # copie du GoBoard à cet état
        self.move     = move        # coup qui a mené ici (None pour la racine)
        self.parent   = parent

        self.wins     = 0           # victoires accumulées depuis ce nœud
        self.visits   = 0           # nombre de fois visité

        self.children       = []    # nœuds enfants développés
        self.untried_moves  = board.legal_moves()   # coups pas encore explorés
        random.shuffle(self.untried_moves)

    # ── Sélection : score UCB1 ──────────────────────────────────────────────

    def ucb(self):
        if self.visits == 0:
            return float('inf')     # jamais visité → priorité absolue
        exploitation = self.wins / self.visits
        exploration  = C_PUCT * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploitation + exploration

    def best_child(self):
        """Retourne l'enfant avec le meilleur score UCB."""
        return max(self.children, key=lambda n: n.ucb())

    # ── État ────────────────────────────────────────────────────────────────

    def is_fully_expanded(self):
        return len(self.untried_moves) == 0

    def is_terminal(self):
        return self.board.consecutive_passes >= 2


class MCTS:
    def __init__(self, board, simulations=300):
        self.root        = Node(deepcopy(board))
        self.simulations = simulations

    # ── 1. Sélection ────────────────────────────────────────────────────────

    def _select(self, node):
        """Descend dans l'arbre en suivant UCB jusqu'à un nœud non développé."""
        while not node.is_terminal():
            if not node.is_fully_expanded():
                return node             # nœud à développer
            node = node.best_child()   # descendre vers le meilleur enfant
        return node

    # ── 2. Expansion ────────────────────────────────────────────────────────

    def _expand(self, node):
        """Crée un enfant pour un coup non encore essayé."""
        move = node.untried_moves.pop()
        new_board = deepcopy(node.board)
        new_board.play(*move)
        child = Node(new_board, move=move, parent=node)
        node.children.append(child)
        return child

    # ── 3. Simulation (rollout) ─────────────────────────────────────────────

    def _rollout(self, node):
        """Joue une partie aléatoire jusqu'à la fin depuis ce nœud."""
        board = deepcopy(node.board)
        player_at_start = board.current_player
        max_moves = board.size * board.size * 3

        moves_played = 0
        while board.consecutive_passes < 2 and moves_played < max_moves:
            # Coups légaux simplifiés pour le rollout : cases vides uniquement
            # (on ignore Ko et suicide — acceptable pour une estimation rapide)
            empty = [
                (r, c)
                for r in range(board.size)
                for c in range(board.size)
                if board.board[r, c] == 0
            ]
            if not empty:
                board.pass_turn()
            else:
                r, c = random.choice(empty)
                # play() retourne False si illégal → on passe simplement
                if not board.play(r, c):
                    board.pass_turn()
            moves_played += 1

        # Décompte final
        territory = board.score_territory()
        score_1   = territory[1] + board.captures[1]
        score_2   = territory[2] + board.captures[2] + 6.5  # komi

        winner = 1 if score_1 > score_2 else 2

        # +1 si le joueur qui devait jouer depuis ce nœud a gagné, -1 sinon
        return 1 if winner == player_at_start else -1

    # ── 4. Rétropropagation ─────────────────────────────────────────────────

    def _backpropagate(self, node, result):
        """Remonte le résultat jusqu'à la racine."""
        while node is not None:
            node.visits += 1
            node.wins   += result
            node   = node.parent
            result = -result    # ce qui est victoire pour moi = défaite pour mon parent

    # ── Boucle principale ───────────────────────────────────────────────────

    def best_move(self):
        """Lance `simulations` itérations et retourne le meilleur coup."""
        for _ in range(self.simulations):
            node = self._select(self.root)

            if not node.is_terminal():
                node = self._expand(node)

            result = self._rollout(node)
            self._backpropagate(node, result)

        if not self.root.children:
            return None     # aucun coup disponible → passe

        # On choisit l'enfant le plus visité (plus robuste que le taux de victoire)
        best = max(self.root.children, key=lambda n: n.visits)
        return best.move


# ── Fonction utilisée par main.py ────────────────────────────────────────────

def bot_mcts(board, simulations=300):
    """
    Remplace bot_random dans bot.py.
    Retourne (row, col) ou None si le bot doit passer.
    """
    tree = MCTS(board, simulations)
    return tree.best_move()
