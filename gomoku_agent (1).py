import random


class GomokuAgent:

    def __init__(self, agent_symbol, blank_symbol, opponent_symbol):
        self.name = __name__
        self.agent_symbol = agent_symbol
        self.blank_symbol = blank_symbol
        self.opponent_symbol = opponent_symbol
        self.directions = [(0, 1), (1, 0), (1, 1), (1, -1)]  # →, ↓, ↘, ↙
        self.candidate_radius = 2

    # ---------------------------------------------------------------
    # Main entry point required by the university interface
    # ---------------------------------------------------------------

    def play(self, board):
        empty_cells = self._get_empty_cells(board)

        if not empty_cells:
            raise RuntimeError("No legal moves available: board is full")

        # Priority 1: Can I win right now?
        for (row, col) in empty_cells:
            if self._is_winning_move(board, row, col, self.agent_symbol):
                return (row, col)

        # Priority 2: Can my opponent win next turn? Block it.
        for (row, col) in empty_cells:
            if self._is_winning_move(board, row, col, self.opponent_symbol):
                return (row, col)

        # Priority 3: no immediate tactics -> think ahead with minimax
        return self.choose_best_move(board, depth=2)

    # ---------------------------------------------------------------
    # Version 1: Legal moves
    # ---------------------------------------------------------------

    def _get_empty_cells(self, board):
        """Return a list of (row, col) tuples for every empty cell."""
        empty = []
        for row in range(len(board)):
            for col in range(len(board[row])):
                if board[row][col] == self.blank_symbol:
                    empty.append((row, col))
        return empty

    # ---------------------------------------------------------------
    # Version 2 + 3: Win detection & blocking
    # ---------------------------------------------------------------

    def _is_winning_move(self, board, row, col, symbol):
        """Would placing `symbol` at (row, col) create 5+ in a row?"""
        board[row][col] = symbol  # temporarily place
        won = self._check_five(board, row, col, symbol)
        board[row][col] = self.blank_symbol  # undo -- must not leave side effects
        return won

    def _check_five(self, board, row, col, symbol):
        """Check all 4 directions through (row, col) for 5+ connected stones."""
        size = len(board)

        for d_row, d_col in self.directions:
            count = 1  # the stone at (row, col) itself

            # count forward
            r, c = row + d_row, col + d_col
            while 0 <= r < size and 0 <= c < size and board[r][c] == symbol:
                count += 1
                r += d_row
                c += d_col

            # count backward
            r, c = row - d_row, col - d_col
            while 0 <= r < size and 0 <= c < size and board[r][c] == symbol:
                count += 1
                r -= d_row
                c -= d_col

            if count >= 5:
                return True

        return False

    # ---------------------------------------------------------------
    # Version 4: Candidate move generation
    # ---------------------------------------------------------------

    def _get_candidate_moves(self, board):
        """
        Return empty cells within `candidate_radius` of any existing stone.
        Falls back to board center if the board is completely empty.
        """
        size = len(board)
        candidates = set()
        has_any_stone = False

        for row in range(size):
            for col in range(size):
                if board[row][col] != self.blank_symbol:
                    has_any_stone = True
                    for dr in range(-self.candidate_radius, self.candidate_radius + 1):
                        for dc in range(-self.candidate_radius, self.candidate_radius + 1):
                            r, c = row + dr, col + dc
                            if 0 <= r < size and 0 <= c < size and board[r][c] == self.blank_symbol:
                                candidates.add((r, c))

        if not has_any_stone:
            center = size // 2
            return [(center, center)]

        return list(candidates)

    # ---------------------------------------------------------------
    # Version 5: Heuristic evaluation
    # ---------------------------------------------------------------

    def evaluate_board(self, board):
        """Positive score = good for us. Negative = good for opponent."""
        my_score = self._score_patterns(board, self.agent_symbol)
        opp_score = self._score_patterns(board, self.opponent_symbol)
        return my_score - opp_score

    def _score_patterns(self, board, symbol):
        """Sum pattern scores for every line of `symbol` stones on the board."""
        size = len(board)
        total = 0

        for row in range(size):
            for col in range(size):
                if board[row][col] != symbol:
                    continue

                for d_row, d_col in self.directions:
                    # Only start counting at the BEGINNING of a sequence,
                    # so a line of 3 stones isn't scored 3 separate times.
                    prev_r, prev_c = row - d_row, col - d_col
                    if 0 <= prev_r < size and 0 <= prev_c < size and board[prev_r][prev_c] == symbol:
                        continue  # not the start -- an earlier cell already scored this line

                    length, open_ends = self._measure_line(board, row, col, d_row, d_col, symbol)
                    total += self._evaluate_pattern(length, open_ends)

        return total

    def _measure_line(self, board, row, col, d_row, d_col, symbol):
        """
        Starting at (row, col), walk forward through matching stones.
        Return (length_of_sequence, number_of_open_ends [0, 1, or 2]).
        """
        size = len(board)
        length = 0
        r, c = row, col
        while 0 <= r < size and 0 <= c < size and board[r][c] == symbol:
            length += 1
            r += d_row
            c += d_col
        end_r, end_c = r, c  # first non-matching cell after the sequence

        start_r, start_c = row - d_row, col - d_col  # first non-matching cell before the sequence

        open_ends = 0
        if 0 <= start_r < size and 0 <= start_c < size and board[start_r][start_c] == self.blank_symbol:
            open_ends += 1
        if 0 <= end_r < size and 0 <= end_c < size and board[end_r][end_c] == self.blank_symbol:
            open_ends += 1

        return length, open_ends

    def _evaluate_pattern(self, length, open_ends):
        """Map (length, open_ends) to a heuristic score. Values are initial -- tune later."""
        if length >= 5:
            return 1_000_000
        if length == 4:
            return 100_000 if open_ends == 2 else 10_000 if open_ends == 1 else 0
        if length == 3:
            return 1_000 if open_ends == 2 else 100 if open_ends == 1 else 0
        if length == 2:
            return 100 if open_ends == 2 else 10 if open_ends == 1 else 0
        return 0

    # ---------------------------------------------------------------
    # Version 6: Minimax  (now extended with Version 7: Alpha-Beta pruning)
    # ---------------------------------------------------------------

    def minimax(self, board, depth, maximizing, alpha=float('-inf'), beta=float('inf'), node_counter=None):
        """
        Returns the heuristic score of the best achievable outcome
        from this board position, `depth` moves ahead.
        `maximizing` = True means it's OUR turn to move; False = opponent's turn.

        `alpha` = best score the maximizing side (us) can already guarantee
                  somewhere else in the tree.
        `beta`  = best score the minimizing side (opponent) can already
                  guarantee somewhere else in the tree.

        These default to -inf/+inf so existing calls like
        minimax(board, depth, maximizing) still behave exactly as before --
        alpha-beta pruning changes HOW FAST we get the answer, never WHAT
        the answer is.

        `node_counter` is an optional list like [0]; if provided, its single
        element is incremented once per node visited, so tests/benchmarks
        can measure how many nodes plain minimax vs. alpha-beta actually
        explore on the same position.
        """
        if node_counter is not None:
            node_counter[0] += 1

        winner_score = self._terminal_score(board)
        if winner_score is not None:
            return winner_score

        if depth == 0:
            return self.evaluate_board(board)

        candidates = self._get_candidate_moves(board)
        symbol = self.agent_symbol if maximizing else self.opponent_symbol

        if maximizing:
            best_score = float('-inf')
            for (row, col) in candidates:
                board[row][col] = symbol
                score = self.minimax(board, depth - 1, False, alpha, beta, node_counter)
                board[row][col] = self.blank_symbol  # undo
                best_score = max(best_score, score)
                alpha = max(alpha, best_score)
                if alpha >= beta:
                    # The opponent already has a way (found elsewhere in the
                    # tree) to hold us to `beta`, which is no better than
                    # what we've already guaranteed (`alpha`). Every move we
                    # haven't checked yet in this loop is now irrelevant.
                    break
            return best_score
        else:
            best_score = float('inf')
            for (row, col) in candidates:
                board[row][col] = symbol
                score = self.minimax(board, depth - 1, True, alpha, beta, node_counter)
                board[row][col] = self.blank_symbol  # undo
                best_score = min(best_score, score)
                beta = min(beta, best_score)
                if alpha >= beta:
                    # Symmetric case: we already have a way to force at
                    # least `alpha` elsewhere, so the opponent will never
                    # let the game reach this branch. Stop exploring it.
                    break
            return best_score

    def _terminal_score(self, board):
        """
        If someone has already won on this board, return an extreme score
        immediately -- no need to search further. Otherwise return None.
        """
        for row in range(len(board)):
            for col in range(len(board[row])):
                symbol = board[row][col]
                if symbol == self.blank_symbol:
                    continue
                if self._check_five(board, row, col, symbol):
                    return 1_000_000 if symbol == self.agent_symbol else -1_000_000
        return None

    def choose_best_move(self, board, depth):
        """
        Top-level call: try every candidate move, run minimax (with
        alpha-beta pruning) on the resulting position, and return the move
        with the best score for us.
        """
        candidates = self._get_candidate_moves(board)
        best_score = float('-inf')
        best_move = candidates[0]  # guaranteed fallback
        alpha = float('-inf')
        beta = float('inf')

        for (row, col) in candidates:
            board[row][col] = self.agent_symbol
            # opponent responds next; alpha carries forward across sibling
            # root moves so later candidates can prune against the best
            # score found by earlier ones
            score = self.minimax(board, depth - 1, False, alpha, beta)
            board[row][col] = self.blank_symbol
            if score > best_score:
                best_score = score
                best_move = (row, col)
            alpha = max(alpha, best_score)

        return best_move
