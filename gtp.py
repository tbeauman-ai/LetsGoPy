"""
gtp.py — Interface GTP (Go Text Protocol) pour CGOS

Usage :
    python3 gtp.py                        # réseau entraîné (gonet_final.pt)
    python3 gtp.py --model mon_model.pt   # modèle personnalisé
    python3 gtp.py --random               # bot aléatoire (debug)
    python3 gtp.py --mcts                 # MCTS pur sans réseau (debug)

CGOS configure la commande dans son fichier de config, ex :
    python3 /chemin/vers/gtp.py --model /chemin/vers/gonet_final.pt
"""

import sys
import argparse
from copy import deepcopy

from board import GoBoard


PROTOCOL_VERSION = "2"
BOT_NAME         = "LetsGoPy"
BOT_VERSION      = "1.0"
COLS             = "ABCDEFGHJKLMNOPQRST"   # pas de I, convention Go


# ── Conversion coordonnées ────────────────────────────────────────────────────

def move_to_gtp(row, col, size):
    """(4, 3) → 'D5' sur un plateau size×size."""
    return f"{COLS[col]}{size - row}"


def gtp_to_move(gtp_str, size):
    """'D5' → (4, 3). Retourne 'pass' si c'est un passe."""
    s = gtp_str.strip().upper()
    if s in ("PASS", ""):
        return "pass"
    col = COLS.index(s[0])
    row = size - int(s[1:])
    return (row, col)


# ── Moteur GTP ────────────────────────────────────────────────────────────────

class GTPEngine:
    def __init__(self, bot_fn):
        """
        bot_fn : fonction (GoBoard) → (row, col) | None
        Si None est retourné, le bot passe.
        """
        self.bot_fn  = bot_fn
        self.board   = GoBoard(size=9)
        self.size    = 9
        self.komi    = 6.5

        # Table des commandes GTP supportées
        self.commands = {
            "protocol_version" : self._protocol_version,
            "name"             : self._name,
            "version"          : self._version,
            "known_command"    : self._known_command,
            "list_commands"    : self._list_commands,
            "quit"             : self._quit,
            "boardsize"        : self._boardsize,
            "clear_board"      : self._clear_board,
            "komi"             : self._komi,
            "play"             : self._play,
            "genmove"          : self._genmove,
            "showboard"        : self._showboard,
            "final_score"      : self._final_score,
        }

    # ── Réponses GTP ─────────────────────────────────────────────────────────

    def _ok(self, msg=""):
        """Réponse succès GTP : '= msg\n\n'"""
        sys.stdout.write(f"= {msg}\n\n")
        sys.stdout.flush()

    def _err(self, msg):
        """Réponse erreur GTP : '? msg\n\n'"""
        sys.stdout.write(f"? {msg}\n\n")
        sys.stdout.flush()

    # ── Commandes de base ─────────────────────────────────────────────────────

    def _protocol_version(self, args):
        self._ok(PROTOCOL_VERSION)

    def _name(self, args):
        self._ok(BOT_NAME)

    def _version(self, args):
        self._ok(BOT_VERSION)

    def _known_command(self, args):
        self._ok("true" if args and args[0] in self.commands else "false")

    def _list_commands(self, args):
        self._ok("\n".join(self.commands.keys()))

    def _quit(self, args):
        self._ok()
        sys.exit(0)

    # ── Commandes de jeu ──────────────────────────────────────────────────────

    def _boardsize(self, args):
        if not args:
            return self._err("missing boardsize argument")
        size = int(args[0])
        if size != 9:
            return self._err("only 9x9 supported")
        self.size  = size
        self.board = GoBoard(size=size)
        self._ok()

    def _clear_board(self, args):
        self.board = GoBoard(size=self.size)
        self._ok()

    def _komi(self, args):
        if args:
            self.komi = float(args[0])
        self._ok()

    def _play(self, args):
        """Enregistre un coup de l'adversaire : 'play black D4'"""
        if len(args) < 2:
            return self._err("missing arguments")
        color_str, gtp_str = args[0].upper(), args[1]
        move = gtp_to_move(gtp_str, self.size)

        if move == "pass":
            self.board.pass_turn()
            return self._ok()

        row, col = move
        if not self.board.play(row, col):
            return self._err(f"illegal move: {gtp_str}")
        self._ok()

    def _genmove(self, args):
        """Génère et joue le coup du bot : 'genmove black'"""
        if not args:
            return self._err("missing color argument")

        # Vérifier que c'est bien notre tour
        color_str = args[0].upper()
        expected  = 1 if color_str == "BLACK" else 2
        if self.board.current_player != expected:
            # Forcer le joueur courant si désynchronisé (tolérance CGOS)
            self.board.current_player = expected

        move = self.bot_fn(self.board)

        if move is None:
            self.board.pass_turn()
            self._ok("pass")
        else:
            row, col = move
            if self.board.play(row, col):
                self._ok(move_to_gtp(row, col, self.size))
            else:
                # Coup illégal inattendu → passer plutôt que crasher
                self.board.pass_turn()
                self._ok("pass")

    def _showboard(self, args):
        """Affiche le plateau en ASCII pour le debug."""
        SYMS = {0: ".", 1: "X", 2: "O"}
        lines = [""]
        lines.append("  " + " ".join(COLS[:self.size]))
        for r in range(self.size):
            row_str = f"{self.size - r:2d} "
            row_str += " ".join(SYMS[self.board.board[r, c]]
                                for c in range(self.size))
            lines.append(row_str)
        self._ok("\n".join(lines))

    def _final_score(self, args):
        """Calcule et retourne le score final."""
        t  = self.board.score_territory()
        sn = t[1] + self.board.captures[1]
        sb = t[2] + self.board.captures[2] + self.komi
        if sn > sb:
            self._ok(f"B+{sn - sb:.1f}")
        else:
            self._ok(f"W+{sb - sn:.1f}")

    # ── Boucle principale ─────────────────────────────────────────────────────

    def run(self):
        """Lit stdin ligne par ligne et dispatch les commandes GTP."""
        while True:
            try:
                line = sys.stdin.readline()
            except KeyboardInterrupt:
                break

            if not line:
                break

            # Nettoyer : supprimer commentaires et espaces
            line = line.split("#")[0].strip()
            if not line:
                continue

            # Extraire l'id optionnel (ex: "42 genmove black")
            parts = line.split()
            if parts[0].isdigit():
                parts = parts[1:]   # on ignore l'id pour l'instant

            if not parts:
                continue

            cmd, args = parts[0].lower(), parts[1:]

            if cmd in self.commands:
                self.commands[cmd](args)
            else:
                self._err(f"unknown command: {cmd}")


# ── Point d'entrée ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="gonet_final.pt",
                        help="Chemin vers le modèle PyTorch")
    parser.add_argument("--random", action="store_true",
                        help="Utiliser le bot aléatoire")
    parser.add_argument("--mcts",   action="store_true",
                        help="Utiliser le MCTS pur sans réseau")
    parser.add_argument("--sims",   type=int, default=100,
                        help="Nombre de simulations MCTS (défaut: 100)")
    args = parser.parse_args()

    if args.random:
        from bot import bot_random
        bot_fn = bot_random

    elif args.mcts:
        from bot import bot_mcts
        bot_fn = lambda board: bot_mcts(board, simulations=args.sims)

    else:
        from bot import bot_neural
        bot_fn = lambda board: bot_neural(board,
                                          simulations=args.sims,
                                          model_path=args.model)

    engine = GTPEngine(bot_fn)
    engine.run()


if __name__ == "__main__":
    main()
