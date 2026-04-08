import numpy as np
import pygame
import random
import sys
import math
from mcts import bot_mcts
# ── Moteur de jeu ─────────────────────────────────────────────────────────────

class GoBoard:
    def __init__(self, size=9):
        self.size = size
        self.board = np.zeros((size, size), dtype=np.int8)
        self.current_player = 1
        self.captures = {1: 0, 2: 0}
        self.ko_point = None
        self.history = []
        self.consecutive_passes = 0

    def neighbors(self, r, c):
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < self.size and 0 <= nc < self.size:
                yield nr, nc

    def get_group(self, row, col):
        color = self.board[row, col]
        visited, group, liberties = set(), set(), set()
        stack = [(row, col)]
        while stack:
            r, c = stack.pop()
            if (r, c) in visited:
                continue
            visited.add((r, c))
            if self.board[r, c] == color:
                group.add((r, c))
                for nr, nc in self.neighbors(r, c):
                    stack.append((nr, nc))
            elif self.board[r, c] == 0:
                liberties.add((r, c))
        return group, liberties

    def play(self, row, col):
        if self.board[row, col] != 0:
            return False
        if (row, col) == self.ko_point:
            return False
        self.board[row, col] = self.current_player
        opponent = 3 - self.current_player
        captured = []
        for nr, nc in self.neighbors(row, col):
            if self.board[nr, nc] == opponent:
                group, libs = self.get_group(nr, nc)
                if not libs:
                    for r, c in group:
                        self.board[r, c] = 0
                    captured.extend(group)
                    self.captures[self.current_player] += len(group)
        self.ko_point = captured[0] if len(captured) == 1 else None
        _, libs = self.get_group(row, col)
        if not libs:
            self.board[row, col] = 0
            return False
        self.history.append(self.board.copy())
        self.consecutive_passes = 0
        self.current_player = opponent
        return True

    def pass_turn(self):
        self.consecutive_passes += 1
        self.ko_point = None
        self.current_player = 3 - self.current_player

    # def legal_moves(self):
    #     moves = []
    #     for r in range(self.size):
    #         for c in range(self.size):
    #             if self.board[r, c] == 0 and (r, c) != self.ko_point:
    #                 self.board[r, c] = self.current_player
    #                 _, libs = self.get_group(r, c)
    #                 opp = 3 - self.current_player
    #                 saves = any(
    #                     not self.get_group(nr, nc)[1]
    #                     for nr, nc in self.neighbors(r, c)
    #                     if self.board[nr, nc] == opp
    #                 )
    #                 self.board[r, c] = 0
    #                 if libs or saves:
    #                     moves.append((r, c))
    #     return moves

    def score_territory(self):
        territory = {1: 0, 2: 0}
        visited = np.zeros((self.size, self.size), dtype=bool)
        for r in range(self.size):
            for c in range(self.size):
                if self.board[r, c] == 0 and not visited[r, c]:
                    region, borders = [], set()
                    stack = [(r, c)]
                    while stack:
                        cr, cc = stack.pop()
                        if visited[cr, cc]:
                            continue
                        visited[cr, cc] = True
                        if self.board[cr, cc] == 0:
                            region.append((cr, cc))
                            for nr, nc in self.neighbors(cr, cc):
                                stack.append((nr, nc))
                        else:
                            borders.add(self.board[cr, cc])
                    if len(borders) == 1:
                        territory[borders.pop()] += len(region)
        return territory


def bot_random(board):
    moves = board.legal_moves()
    return random.choice(moves) if moves else None


# ── Fond procédural japonisant ────────────────────────────────────────────────

def make_background(w, h):
    surf = pygame.Surface((w, h))

    # Dégradé vertical beige chaud → vert brumeux
    for y in range(h):
        t = y / h
        r = int(235 - t * 35)
        g = int(225 - t * 18)
        b = int(200 - t * 28)
        pygame.draw.line(surf, (r, g, b), (0, y), (w, y))

    rng = random.Random(42)

    # Bambous
    for _ in range(20):
        x = rng.randint(0, w)
        stalk_h = rng.randint(h // 2, int(h * 0.95))
        thickness = rng.randint(3, 9)
        alpha_factor = rng.uniform(0.18, 0.55)
        base_g = (rng.randint(55,95), rng.randint(105,155), rng.randint(45,85))
        color = tuple(int(c * alpha_factor + 220 * (1 - alpha_factor)) for c in base_g)
        dark  = tuple(max(0, c - 18) for c in color)

        seg_h = rng.randint(38, 68)
        y_cur = h - stalk_h
        while y_cur < h:
            seg_end = min(y_cur + seg_h, h)
            pygame.draw.line(surf, color, (x, y_cur), (x, seg_end), thickness)
            pygame.draw.ellipse(surf, dark, (x - thickness, seg_end - 4, thickness*2, 8))
            if rng.random() > 0.35:
                ll = rng.randint(18, 48)
                ld = rng.choice([-1, 1])
                pygame.draw.line(surf, color,
                                 (x, seg_end),
                                 (x + ld*ll, seg_end - rng.randint(5,14)), 2)
            y_cur = seg_end + 2

    # Voiles de brume
    mist = pygame.Surface((w, h), pygame.SRCALPHA)
    for i in range(7):
        my = int(h * (0.15 + i * 0.11))
        mh = rng.randint(25, 75)
        alpha = rng.randint(18, 45)
        pygame.draw.rect(mist, (255, 252, 238, alpha), (0, my, w, mh))
    surf.blit(mist, (0, 0))

    # Pétales de cerisier
    for _ in range(14):
        px_ = rng.randint(0, w)
        py_ = rng.randint(0, h)
        pr  = rng.randint(3, 7)
        ps  = pygame.Surface((pr*2+2, pr*2+2), pygame.SRCALPHA)
        pygame.draw.ellipse(ps, (238, 175, 185, rng.randint(70, 150)),
                            (1, 1, pr*2, pr*2))
        surf.blit(ps, (px_ - pr, py_ - pr))

    return surf


# ── Dessin d'une pierre avec reflet ──────────────────────────────────────────

def draw_stone(surf, cx, cy, radius, player):
    if player == 1:
        base   = (26, 22, 18)
        mid    = (55, 50, 44)
        shine  = (95, 88, 78)
    else:
        base   = (242, 238, 228)
        mid    = (252, 250, 244)
        shine  = (255, 255, 255)

    # ombre portée
    shadow = pygame.Surface((radius*2+6, radius*2+6), pygame.SRCALPHA)
    pygame.draw.circle(shadow, (0,0,0,55), (radius+3, radius+5), radius)
    surf.blit(shadow, (cx - radius - 3, cy - radius - 3))

    pygame.draw.circle(surf, base, (cx, cy), radius)
    # léger dégradé simulé avec un cercle plus clair décalé
    inner_r = max(1, int(radius * 0.72))
    pygame.draw.circle(surf, mid, (cx - radius//6, cy - radius//6), inner_r)
    # reflet
    shine_r = max(2, radius // 4)
    pygame.draw.circle(surf, shine,
                       (cx - radius//3, cy - radius//3), shine_r)


# ── Classe principale ─────────────────────────────────────────────────────────

class GoGame:
    SIZE    = 9
    WIN_W   = 920
    WIN_H   = 700
    B_MARG  = 58    # marge intérieure du plateau
    B_PAD   = 30    # décalage plateau depuis le bord fenêtre

    GOBAN_LIGHT = (205, 168,  98)
    GOBAN_DARK  = (152, 112,  48)
    LINE_COL    = ( 72,  48,  18)
    STAR_COL    = ( 52,  34,  10)
    TEXT_LIGHT  = (245, 238, 218)
    TEXT_MID    = (200, 182, 148)
    TEXT_DARK   = ( 48,  32,  12)
    BTN_COL     = (110,  72,  22)
    BTN_HOV     = (155, 105,  45)
    MSG_OK      = (200, 230, 180)
    MSG_ERR     = (230, 100,  80)

    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((self.WIN_W, self.WIN_H))
        pygame.display.set_caption("围碁  ·  Go 9×9")
        self.clock = pygame.time.Clock()

        # Géométrie du goban
        self.bs   = min(self.WIN_H - 2*self.B_PAD, 560)
        self.cell = (self.bs - 2*self.B_MARG) / (self.SIZE - 1)
        self.bx   = self.B_PAD
        self.by   = (self.WIN_H - self.bs) // 2
        self.sr   = int(self.cell * 0.455)

        self.game      = GoBoard(self.SIZE)
        self.bg        = make_background(self.WIN_W, self.WIN_H)
        self.message   = "À toi de jouer  ●"
        self.msg_color = self.MSG_OK
        self.game_over = False
        self.hover     = None
        self._btn_pass = None
        self._btn_quit = None
        self.go_scores = None

        self.font_title = pygame.font.SysFont("Georgia", 26, italic=True)
        self.font_med   = pygame.font.SysFont("Georgia", 16)
        self.font_sm    = pygame.font.SysFont("Georgia", 13)

    # ── Géométrie ─────────────────────────────────────────────────────────────

    def c2px(self, r, c):
        return (int(self.bx + self.B_MARG + c * self.cell),
                int(self.by + self.B_MARG + r * self.cell))

    def px2c(self, x, y):
        col = (x - self.bx - self.B_MARG + self.cell/2) / self.cell
        row = (y - self.by - self.B_MARG + self.cell/2) / self.cell
        r, c = int(row), int(col)
        if 0 <= r < self.SIZE and 0 <= c < self.SIZE:
            return r, c
        return None

    # ── Dessin goban ──────────────────────────────────────────────────────────

    def draw_goban(self):
        bx, by, bs = self.bx, self.by, self.bs
        pygame.draw.rect(self.screen, self.GOBAN_DARK,  (bx-5, by-5, bs+10, bs+10), border_radius=10)
        pygame.draw.rect(self.screen, self.GOBAN_LIGHT, (bx,   by,   bs,    bs),    border_radius=7)

        # Grain bois
        rng2 = random.Random(7)
        for i in range(0, bs, 9):
            a = rng2.randint(0, 14)
            s = pygame.Surface((bs, 1), pygame.SRCALPHA)
            s.fill((110, 72, 16, a))
            self.screen.blit(s, (bx, by + i))

        # Grille
        for i in range(self.SIZE):
            x0, y0 = self.c2px(0, i)
            x1, y1 = self.c2px(self.SIZE-1, i)
            r0, s0 = self.c2px(i, 0)
            r1, s1 = self.c2px(i, self.SIZE-1)
            pygame.draw.line(self.screen, self.LINE_COL, (x0, y0), (x1, y1), 1)
            pygame.draw.line(self.screen, self.LINE_COL, (r0, s0), (r1, s1), 1)

        # Étoiles hoshi
        for r, c in [(2,2),(2,6),(6,2),(6,6),(4,4)]:
            px, py = self.c2px(r, c)
            pygame.draw.circle(self.screen, self.STAR_COL, (px, py), 4)

        # Labels
        COLS = 'ABCDEFGHJK'
        for i in range(self.SIZE):
            cx, _ = self.c2px(0, i)
            _, ry = self.c2px(i, 0)
            cl = self.font_sm.render(COLS[i], True, self.TEXT_DARK)
            rl = self.font_sm.render(str(self.SIZE - i), True, self.TEXT_DARK)
            self.screen.blit(cl, (cx - cl.get_width()//2,
                                  by + bs - self.B_MARG//2 + 5))
            self.screen.blit(rl, (bx + self.B_MARG//2 - rl.get_width() - 5,
                                  ry - rl.get_height()//2))

    def draw_stones(self):
        for r in range(self.SIZE):
            for c in range(self.SIZE):
                v = self.game.board[r, c]
                if v:
                    px, py = self.c2px(r, c)
                    draw_stone(self.screen, px, py, self.sr, v)

    def draw_hover(self):
        if (self.hover and not self.game_over
                and self.game.current_player == 1
                and self.game.board[self.hover] == 0):
            px, py = self.c2px(*self.hover)
            s = pygame.Surface((self.sr*2, self.sr*2), pygame.SRCALPHA)
            pygame.draw.circle(s, (28, 22, 16, 110),
                               (self.sr, self.sr), self.sr)
            self.screen.blit(s, (px - self.sr, py - self.sr))

    # ── Panneau latéral ───────────────────────────────────────────────────────

    def draw_panel(self):
        px = self.bx + self.bs + 28
        py = self.by + 10

        t = self.font_title.render("囲碁  Go", True, self.TEXT_LIGHT)
        self.screen.blit(t, (px, py)); py += 48

        pygame.draw.line(self.screen, self.TEXT_MID, (px, py), (px+195, py), 1)
        py += 14

        for label, player in [("Noir  ●", 1), ("Blanc ○", 2)]:
            lbl = self.font_med.render(label, True, self.TEXT_LIGHT)
            cap = self.font_sm.render(f"captures : {self.game.captures[player]}",
                                      True, self.TEXT_MID)
            self.screen.blit(lbl, (px, py))
            self.screen.blit(cap, (px + 8, py + 22))
            py += 52

        pygame.draw.line(self.screen, self.TEXT_MID, (px, py), (px+195, py), 1)
        py += 14

        msg = self.font_med.render(self.message, True, self.msg_color)
        self.screen.blit(msg, (px, py)); py += 44

        # Boutons
        mx, my = pygame.mouse.get_pos()
        self._btn_pass = pygame.Rect(px, py,      170, 40)
        self._btn_quit = pygame.Rect(px, py + 54, 170, 40)

        for rect, label in [(self._btn_pass, "Passer mon tour"),
                            (self._btn_quit, "Quitter")]:
            hov = rect.collidepoint(mx, my)
            pygame.draw.rect(self.screen, self.BTN_HOV if hov else self.BTN_COL,
                             rect, border_radius=7)
            pygame.draw.rect(self.screen, (210, 178, 112), rect, 1, border_radius=7)
            lbl = self.font_med.render(label, True, self.TEXT_LIGHT)
            self.screen.blit(lbl, (rect.x + rect.w//2 - lbl.get_width()//2,
                                   rect.y + rect.h//2 - lbl.get_height()//2))

    # ── Écran de fin ──────────────────────────────────────────────────────────

    def draw_gameover(self):
        sn, sb = self.go_scores
        ov = pygame.Surface((self.WIN_W, self.WIN_H), pygame.SRCALPHA)
        ov.fill((0, 0, 0, 165))
        self.screen.blit(ov, (0, 0))

        cx, cy = self.WIN_W//2, self.WIN_H//2
        box = pygame.Rect(cx-210, cy-130, 420, 260)
        pygame.draw.rect(self.screen, (38, 28, 16), box, border_radius=14)
        pygame.draw.rect(self.screen, (200, 165, 100), box, 2, border_radius=14)

        title = self.font_title.render("Fin de partie", True, (240, 218, 162))
        self.screen.blit(title, (cx - title.get_width()//2, cy - 112))

        winner = "Noir gagne !" if sn > sb else "Blanc gagne !"
        lines = [f"Score Noir  : {sn:.1f}",
                 f"Score Blanc : {sb:.1f}  (komi +6.5)",
                 winner]
        colors = [self.TEXT_LIGHT, self.TEXT_LIGHT, (145, 225, 145)]
        for i, (line, col) in enumerate(zip(lines, colors)):
            lbl = self.font_med.render(line, True, col)
            self.screen.blit(lbl, (cx - lbl.get_width()//2, cy - 52 + i*40))

        hint = self.font_sm.render("Appuie sur Q pour quitter", True, self.TEXT_MID)
        self.screen.blit(hint, (cx - hint.get_width()//2, cy + 98))

    # ── Logique ───────────────────────────────────────────────────────────────

    def end_game(self):
        self.game_over = True
        t = self.game.score_territory()
        sn = t[1] + self.game.captures[1]
        sb = t[2] + self.game.captures[2] + 6.5
        self.go_scores = (sn, sb)

    def bot_turn(self):
        pygame.time.wait(280)
        # move = bot_random(self.game)
        move = bot_mcts(self.game)
        if move is None:
            self.game.pass_turn()
            self.message = "Le bot passe."
            self.msg_color = self.TEXT_MID
            if self.game.consecutive_passes >= 2:
                self.end_game()
        else:
            self.game.play(*move)
            COLS = 'ABCDEFGHJK'
            self.message = f"Bot → {COLS[move[1]]}{self.SIZE - move[0]}"
            self.msg_color = self.TEXT_MID

    def handle_click(self, pos):
        if self.game_over:
            return
        if self._btn_pass and self._btn_pass.collidepoint(pos):
            self.game.pass_turn()
            self.message = "Tu passes."
            self.msg_color = self.TEXT_MID
            if self.game.consecutive_passes >= 2:
                self.end_game()
            else:
                self.bot_turn()
            return
        if self._btn_quit and self._btn_quit.collidepoint(pos):
            pygame.quit(); sys.exit()
        if self.game.current_player != 1:
            return
        cell = self.px2c(*pos)
        if cell is None:
            return
        r, c = cell
        if self.game.play(r, c):
            COLS = 'ABCDEFGHJK'
            self.message = f"Tu joues {COLS[c]}{self.SIZE - r}"
            self.msg_color = self.MSG_OK
            if not self.game_over:
                self.bot_turn()
        else:
            self.message = "Coup illégal !"
            self.msg_color = self.MSG_ERR

    # ── Boucle ────────────────────────────────────────────────────────────────

    def run(self):
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit(); sys.exit()
                if event.type == pygame.KEYDOWN and event.key == pygame.K_q:
                    pygame.quit(); sys.exit()
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.handle_click(event.pos)
                if event.type == pygame.MOUSEMOTION:
                    self.hover = self.px2c(*event.pos)

            self.screen.blit(self.bg, (0, 0))
            self.draw_goban()
            self.draw_hover()
            self.draw_stones()
            self.draw_panel()
            if self.game_over:
                self.draw_gameover()

            pygame.display.flip()
            self.clock.tick(60)


if __name__ == '__main__':
    GoGame().run()
