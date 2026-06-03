# TicTacToe GPUs

## Overview

This is a CUDA project whose main idea is to use more than GPU so they can compete against each other while playing Tic-Tac-Toe.

Instead of running everything on a single GPU, the program selects two available CUDA devices and assigns one to each player:

- Player 0: `X`
- Player 1: `O`

Each GPU evaluates the board on its turn and decides its move using a simple heuristic:

- If it can win on that turn, it chooses a winning position.
- If it cannot win, it tries to block the opponent.
- If there is no immediate threat, it plays a random valid cell.

The goal of the experiment is to show a competitive multi-GPU setup. Each graphics card represents an independent player that analyzes the board on its own device and returns a list of possible actions. The host coordinates the turns, updates the shared game state, and prints the board to the console after every move.

Even though Tic-Tac-Toe is a very small problem for CUDA, the value of this project is in the concept:

- selecting multiple GPUs;
- launching work on different devices;
- coordinating execution from the CPU with threads;
- sharing a common game state;
- simulating direct competition between accelerators.

## Requirements

- NVIDIA CUDA Toolkit
- `nvcc`
- At least 2 CUDA-compatible GPUs
- A compiler with C++17 support

## How it works

1. The program detects how many CUDA GPUs are available.
2. It sorts the devices by free memory.
3. It chooses the two best GPUs to play the game.
4. It creates an empty 3x3 board and randomly selects the starting player.
5. It launches one CPU thread per player.
6. Each thread binds itself to its GPU with `cudaSetDevice(...)`.
7. On every turn, the GPU evaluates the 9 board cells with a CUDA kernel.
8. The host collects the computed actions and applies the best available move.
9. The game ends when someone wins or when the board is full.

## Code structure

- `tictactoe.cu`: main game logic, GPU selection, CUDA kernel, and player execution.
- `tictactoe.cuh`: declarations and helper headers.
- `Makefile`: build configuration using `nvcc`.

## Build

From the project directory:

```bash
make build
```

The binary is generated at:

```bash
bin/tictactoe
```

## Run

```bash
./bin/tictactoe
```

During execution, the program prints:

- the initial board;
- the player who starts;
- the selected GPUs;
- the board state after each turn;
- the final result: win or draw.

## Technical details

The `playGame` kernel checks each board cell and classifies it as:

- `-1`: invalid move;
- `0`: valid move;
- `1`: defensive move;
- `2`: winning move.

Based on that information, the host chooses an action with the following priority:

1. win;
2. defend;
3. play a random free cell.

The board state is stored in host memory and copied to the corresponding device on each turn. Each player works on its own GPU, but both share the same logical game state coordinated by the CPU.

## Current limitations

- The project requires at least 2 GPUs; if only one is available, it exits with an error.
- The board is very small, so the goal is more demonstrative than performance-oriented.
- The strategy does not use learning or minimax; it only uses a simple heuristic.
- Synchronization between players is handled with CPU threads and short active waiting.

## Academic purpose

This project works as a simple example of parallel and multi-GPU programming on a small and easy-to-visualize problem. The idea is not to solve Tic-Tac-Toe in the most efficient way possible, but to demonstrate how multiple graphics cards can participate in the same simulation and compete against each other.
