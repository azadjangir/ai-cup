"""
Play Gomoku against your GomokuAgent in the terminal.

Usage:
    python3 play_gomoku.py                # 15x15 board, you play O, agent plays X (agent moves first)
    python3 play_gomoku.py --size 9        # smaller board, easier to test quickly
    python3 play_gomoku.py --human-first   # you move first instead of the agent
    python3 play_gomoku.py --depth 3       # minimax search depth for the agent (default 2)
"""

import argparse
import time

from gomoku_agent import GomokuAgent

BLANK = '.'
HUMAN = 'O'
AGENT = 'X'


def print_board(board):
    size = len(board)
    col_header = '   ' + ' '.join(f'{c:>2}' for c in range(size))
    print(col_header)
    for r, row in enumerate(board):
        print(f'{r:>2} ' + '  '.join(row))
    print()


def check_five(board, row, col, symbol):
    size = len(board)
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for d_row, d_col in directions:
        count = 1
        r, c = row + d_row, col + d_col
        while 0 <= r < size and 0 <= c < size and board[r][c] == symbol:
            count += 1
            r += d_row
            c += d_col
        r, c = row - d_row, col - d_col
        while 0 <= r < size and 0 <= c < size and board[r][c] == symbol:
            count += 1
            r -= d_row
            c -= d_col
        if count >= 5:
            return True
    return False


def board_full(board):
    return all(cell != BLANK for row in board for cell in row)


def get_human_move(board):
    size = len(board)
    while True:
        raw = input(f"Your move as 'row,col' (0-{size-1}): ").strip()
        try:
            parts = raw.replace(' ', ',').split(',')
            parts = [p for p in parts if p != '']
            row, col = int(parts[0]), int(parts[1])
        except (ValueError, IndexError):
            print("Couldn't parse that. Example input: 7,7")
            continue
        if not (0 <= row < size and 0 <= col < size):
            print(f"Out of range. Row and col must be 0-{size-1}.")
            continue
        if board[row][col] != BLANK:
            print("That cell is already taken.")
            continue
        return row, col


def main():
    parser = argparse.ArgumentParser(description="Play Gomoku against GomokuAgent")
    parser.add_argument('--size', type=int, default=15, help='board size (default 15)')
    parser.add_argument('--human-first', action='store_true', help='human moves first')
    parser.add_argument('--depth', type=int, default=2, help='minimax depth for the agent')
    args = parser.parse_args()

    board = [[BLANK for _ in range(args.size)] for _ in range(args.size)]
    agent = GomokuAgent(agent_symbol=AGENT, blank_symbol=BLANK, opponent_symbol=HUMAN)

    print(f"\nYou are '{HUMAN}', the agent is '{AGENT}'. Board size: {args.size}x{args.size}\n")
    print_board(board)

    human_turn = args.human_first

    while True:
        if human_turn:
            row, col = get_human_move(board)
            board[row][col] = HUMAN
            print_board(board)
            if check_five(board, row, col, HUMAN):
                print("You win!")
                break
        else:
            print("Agent is thinking...")
            start = time.time()
            row, col = agent.play(board)
            elapsed = time.time() - start
            board[row][col] = AGENT
            print(f"Agent plays ({row}, {col})  [{elapsed:.2f}s]")
            print_board(board)
            if check_five(board, row, col, AGENT):
                print("Agent wins!")
                break

        if board_full(board):
            print("Draw! Board is full.")
            break

        human_turn = not human_turn


if __name__ == "__main__":
    main()