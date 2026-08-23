from gomoku_agent import GomokuAgent


def make_empty_board(size=15, blank='.'):
    return [[blank for _ in range(size)] for _ in range(size)]


def test_version1():
    agent = GomokuAgent(agent_symbol='X', blank_symbol='.', opponent_symbol='O')

    board = make_empty_board()
    move = agent.play(board)
    row, col = move
    assert 0 <= row < 15 and 0 <= col < 15
    assert board[row][col] == '.'
    print("V1: Empty board test passed:", move)

    board = [['X' for _ in range(15)] for _ in range(15)]
    board[7][7] = '.'
    move = agent.play(board)
    assert move == (7, 7)
    print("V1: Nearly-full board test passed:", move)


def test_version2_3():
    agent = GomokuAgent(agent_symbol='X', blank_symbol='.', opponent_symbol='O')

    board = make_empty_board()
    for c in range(4):
        board[7][c] = 'X'
    move = agent.play(board)
    assert move == (7, 4), f"Expected (7,4), got {move}"
    print("V2/3: Test A (win, horizontal) passed:", move)

    board = make_empty_board()
    for c in range(4):
        board[7][c] = 'O'
    move = agent.play(board)
    assert move == (7, 4), f"Expected block at (7,4), got {move}"
    print("V2/3: Test B (block) passed:", move)

    board = make_empty_board()
    for r in range(4):
        board[r][3] = 'X'
    move = agent.play(board)
    assert move == (4, 3)
    print("V2/3: Test D (win, vertical) passed:", move)

    board = make_empty_board()
    for i in range(4):
        board[i][i] = 'X'
    move = agent.play(board)
    assert move == (4, 4)
    print("V2/3: Test E (win, diagonal) passed:", move)

    board = make_empty_board()
    for c in range(4):
        board[7][c] = 'X'
    for c in range(4):
        board[9][c] = 'O'
    move = agent.play(board)
    assert move == (7, 4), f"Should prefer winning over blocking, got {move}"
    print("V2/3: Test F (win > block priority) passed:", move)


def test_version4():
    agent = GomokuAgent(agent_symbol='X', blank_symbol='.', opponent_symbol='O')

    board = make_empty_board()
    candidates = agent._get_candidate_moves(board)
    assert candidates == [(7, 7)], f"Expected center fallback, got {candidates}"
    print("V4: Empty board -> center fallback passed:", candidates)

    board = make_empty_board()
    board[0][0] = 'X'
    candidates = agent._get_candidate_moves(board)
    assert len(candidates) < 20, f"Expected a small local neighborhood, got {len(candidates)} cells"
    assert all(0 <= r <= 2 and 0 <= c <= 2 for r, c in candidates)
    print(f"V4: Corner stone -> {len(candidates)} candidates, all local. Passed.")

    board = make_empty_board()
    board[0][0] = 'X'
    board[14][14] = 'O'
    candidates = agent._get_candidate_moves(board)
    near_corner1 = [c for c in candidates if c[0] <= 2 and c[1] <= 2]
    near_corner2 = [c for c in candidates if c[0] >= 12 and c[1] >= 12]
    assert len(near_corner1) > 0 and len(near_corner2) > 0
    assert len(near_corner1) + len(near_corner2) == len(candidates)
    print(f"V4: Two clusters test passed: {len(near_corner1)} near corner1, {len(near_corner2)} near corner2")

    board = make_empty_board()
    for c in range(4):
        board[7][c] = 'X'
    move = agent.play(board)
    assert move == (7, 4)
    print("V4: Win priority still works with candidates in place:", move)


def test_version5():
    agent = GomokuAgent(agent_symbol='X', blank_symbol='.', opponent_symbol='O')

    board = make_empty_board()
    for c in range(5, 8):
        board[7][c] = 'X'
    score = agent._score_patterns(board, 'X')
    assert score == 1000, f"Expected 1000 (open three), got {score}"
    print("V5: Open three (no double counting) passed:", score)

    board = make_empty_board()
    board[7][4] = 'O'
    for c in range(5, 8):
        board[7][c] = 'X'
    score = agent._score_patterns(board, 'X')
    assert score == 100, f"Expected 100 (closed three), got {score}"
    print("V5: Closed three passed:", score)

    board = make_empty_board()
    board[7][4] = 'O'
    for c in range(5, 8):
        board[7][c] = 'X'
    board[7][8] = 'O'
    score = agent._score_patterns(board, 'X')
    assert score == 0, f"Expected 0 (dead three), got {score}"
    print("V5: Dead three passed:", score)

    board = make_empty_board()
    for c in range(5, 9):
        board[7][c] = 'X'
    score = agent._score_patterns(board, 'X')
    assert score == 100_000, f"Expected 100000 (open four), got {score}"
    print("V5: Open four passed:", score)

    board = make_empty_board()
    for c in range(5, 8):
        board[7][c] = 'X'
        board[9][c] = 'O'
    total = agent.evaluate_board(board)
    assert total == 0, f"Expected 0 (equal threats cancel out), got {total}"
    print("V5: evaluate_board symmetry passed:", total)


def test_version6():
    agent = GomokuAgent(agent_symbol='X', blank_symbol='.', opponent_symbol='O')

    board = make_empty_board()
    board[7][6] = 'X'
    board[7][7] = 'X'
    board[9][9] = 'O'
    move = agent.choose_best_move(board, depth=2)

    # Verify optimality directly: chosen move's minimax score must equal
    # the best score among ALL candidates (not a hand-guessed square).
    candidates = agent._get_candidate_moves(board)
    best_possible = float('-inf')
    for (row, col) in candidates:
        board[row][col] = agent.agent_symbol
        score = agent.minimax(board, 1, False)
        board[row][col] = agent.blank_symbol
        best_possible = max(best_possible, score)

    board[move[0]][move[1]] = agent.agent_symbol
    chosen_score = agent.minimax(board, 1, False)
    board[move[0]][move[1]] = agent.blank_symbol

    assert chosen_score == best_possible, (
        f"choose_best_move picked {move} (score {chosen_score}), "
        f"but a better score {best_possible} was available"
    )
    print(f"V6: Minimax picks a truly optimal move ({move}, score {chosen_score})")

    board = make_empty_board()
    for c in range(5):
        board[7][c] = 'X'
    score = agent._terminal_score(board)
    assert score == 1_000_000, f"Expected win score, got {score}"
    print("V6: Terminal score (already won) passed:", score)

    board = make_empty_board()
    board[7][7] = 'X'
    assert agent._terminal_score(board) is None
    print("V6: Terminal score (no winner yet) passed")

    board = make_empty_board()
    board[7][7] = 'X'
    board[8][8] = 'O'
    board_copy_before = [row[:] for row in board]
    agent.choose_best_move(board, depth=2)
    assert board == board_copy_before, "Board was mutated by minimax simulation!"
    print("V6: Board integrity after minimax passed")


def test_version7():
    agent = GomokuAgent(agent_symbol='X', blank_symbol='.', opponent_symbol='O')

    # Build a mid-game-ish position with several stones so the tree has
    # real branching to prune.
    board = make_empty_board()
    board[7][7] = 'X'
    board[7][8] = 'X'
    board[8][7] = 'O'
    board[6][6] = 'O'
    board[9][9] = 'X'

    depth = 3

    # Plain minimax: alpha=-inf, beta=+inf the whole way down, so no
    # pruning ever triggers -- this is our "ground truth" node count.
    plain_counter = [0]
    plain_score = agent.minimax(board, depth, True,
                                 float('-inf'), float('inf'), plain_counter)

    # Alpha-beta with real bounds narrowed by choose_best_move-style usage:
    # simulate the same root-level narrowing so pruning actually kicks in.
    ab_counter = [0]
    candidates = agent._get_candidate_moves(board)
    alpha = float('-inf')
    beta = float('inf')
    ab_best = float('-inf')
    for (row, col) in candidates:
        board[row][col] = agent.agent_symbol
        score = agent.minimax(board, depth - 1, False, alpha, beta, ab_counter)
        board[row][col] = agent.blank_symbol
        ab_best = max(ab_best, score)
        alpha = max(alpha, ab_best)

    # Board must be unchanged after all this simulation.
    assert board[7][7] == 'X' and board[7][8] == 'X' and board[8][7] == 'O'
    assert board[6][6] == 'O' and board[9][9] == 'X'

    # Alpha-beta must explore strictly fewer (or at worst equal) nodes...
    assert ab_counter[0] <= plain_counter[0], (
        f"Alpha-beta explored {ab_counter[0]} nodes, "
        f"plain minimax explored {plain_counter[0]} -- pruning isn't helping"
    )
    # ...and for a position with real branching it should actually prune
    # something, not just tie.
    assert ab_counter[0] < plain_counter[0], (
        "Alpha-beta explored the same number of nodes as plain minimax; "
        "expected some branches to be pruned on this position"
    )
    print(f"V7: Alpha-beta pruned nodes -- plain minimax: {plain_counter[0]} nodes, "
          f"alpha-beta: {ab_counter[0]} nodes "
          f"({100 * (1 - ab_counter[0] / plain_counter[0]):.1f}% fewer)")

    # Same result comparison as V6, but now going through the (default)
    # alpha-beta-enabled minimax -- proves pruning changes speed, not answer.
    board2 = make_empty_board()
    board2[7][6] = 'X'
    board2[7][7] = 'X'
    board2[9][9] = 'O'
    move = agent.choose_best_move(board2, depth=2)

    candidates2 = agent._get_candidate_moves(board2)
    best_possible = float('-inf')
    for (row, col) in candidates2:
        board2[row][col] = agent.agent_symbol
        score = agent.minimax(board2, 1, False)  # full window -> exact score
        board2[row][col] = agent.blank_symbol
        best_possible = max(best_possible, score)

    board2[move[0]][move[1]] = agent.agent_symbol
    chosen_score = agent.minimax(board2, 1, False)
    board2[move[0]][move[1]] = agent.blank_symbol

    assert chosen_score == best_possible, (
        f"With alpha-beta enabled, choose_best_move picked {move} "
        f"(score {chosen_score}) but a better score {best_possible} existed"
    )
    print(f"V7: choose_best_move still finds the true optimum with pruning on "
          f"({move}, score {chosen_score})")


if __name__ == "__main__":
    test_version1()
    test_version2_3()
    test_version4()
    test_version5()
    test_version6()
    test_version7()
    print("\nAll tests passed.")
