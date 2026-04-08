import numpy as np

class GoBoard:
    def __init__(self, size=9):
        self.size = size
        self.board = np.zeros((size, size), dtype=np.int8)
        self.current_player = 1
        self.captures = {1: 0, 2: 0}
        self.ko_point = None
        self.history = []
        self.consecutive_passes = 0
    
    def get_group(self, row, col):
        color = self.board[row, col]
        visited, group, liberties = set(), set(), set() #set fait quoi exactement ?
        stack = [(row, col)] # je comprends pas trop ce que c'est stack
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
    
    def legal_moves(self):
        moves = []
        for r in range(self.size):
            for c in range(self.size):
                if self.board[r, c] == 0 and (r, c) != self.ko_point:
                    self.board[r, c] = self.current_player
                    _, libs = self.get_group(r, c)
                    opp = 3 - self.current_player
                    saves = any(
                        not self.get_group(nr, nc)[1]
                        for nr, nc in self.neighbors(r, c)
                        if self.board[nr, nc] == opp
                    )
                    self.board[r, c] = 0
                    if libs or saves:
                        moves.append((r, c))
        return moves
        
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

    def neighbors(self, r, c):
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if (0 <= nr < self.size and 0 <= nc < self.size):
                yield nr, nc #yield ?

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
        self.current_player = opponent
        self.consecutive_passes = 0
        return True
    
    def pass_turn(self):
        self.consecutive_passes += 1
        self.ko_point = None
        self.current_player = 3 - self.current_player