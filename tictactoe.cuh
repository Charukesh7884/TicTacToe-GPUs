#include <iostream>
#include <tuple>
#include <random>
#include <thread>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <vector>
#include <cuda_runtime.h>

struct Game;
struct Player;
__global__ void playGame(Player d_player, Game *d_game, int *d_actions, int num_cells);
__device__ bool checkWin(Game *d_game, int idx, Player d_player);
__device__ bool checkDefense(Game *d_game, int idx, Player d_player);
__host__ void printBoard(const Game *game);
__host__ void initializeHostGame(Game *game);
__host__ Game *allocateGameDeviceMemory();
__host__ int *allocateActionsDeviceMemory(int num_cells);
__host__ void copyActionsFromHostToDevice(int *d_actions, int *h_actions, int num_cells);
__host__ void copyActionsFromDeviceToHost(int *h_actions, int *d_actions, int num_cells);
__host__ void copyGameFromHostToDevice(Game *d_game, Game *h_game);
__host__ void copyGameFromDeviceToHost(Game *h_game, Game *d_game);
__host__ void executeKernel(Player player, Game *d_game, int *d_actions, int num_cells);
__host__ void worker(Player player, Game *h_game, int num_cells);
__host__ std::tuple<int, int> getBestDevices();
__host__ void cleanup(Game *d_game, int *d_actions);
