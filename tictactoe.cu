#include "tictactoe.cuh"

struct Game
{
    char board[9];
    int current_player;
    bool game_over;
};

struct Player
{
    int id;
    char mark;
    int device_id;
};

__global__ void playGame(Player d_player, Game *d_game, int *d_actions, int num_cells)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_cells)
    {
        if (d_game->board[idx] != ' ')
        {
            d_actions[idx] = -1; // Invalid move
        }
        else if (d_game->board[idx] == ' ')
        {
            if (checkWin(d_game, idx, d_player))
            {
                d_actions[idx] = 2; // Winning move
            }
            else if (checkDefense(d_game, idx, d_player))
            {
                d_actions[idx] = 1; // Defensive move
            }
            else
            {
                d_actions[idx] = 0; // Valid move but not winning nor defensive
            }
        }
    }
}

__device__ bool checkWin(Game *d_game, int idx, Player d_player)
{
    int num_row = idx / 3;
    int num_col = idx % 3;
    int row_start = num_row * 3;

    // Check row: need other 2 positions in same row to have mark
    int count = 0;
    for (int i = 0; i < 3; i++)
    {
        if (d_game->board[row_start + i] == d_player.mark)
            count++;
    }
    if (count == 2)
        return true; // With idx placement, will have 3 in row

    // Check column: need other 2 positions in same column to have mark
    count = 0;
    for (int i = 0; i < 3; i++)
    {
        if (d_game->board[i * 3 + num_col] == d_player.mark)
            count++;
    }
    if (count == 2)
        return true; // With idx placement, will have 3 in column

    // Check main diagonal (0, 4, 8)
    if (idx == 0 || idx == 4 || idx == 8)
    {
        count = 0;
        if (d_game->board[0] == d_player.mark)
            count++;
        if (d_game->board[4] == d_player.mark)
            count++;
        if (d_game->board[8] == d_player.mark)
            count++;
        if (count == 2)
            return true;
    }

    // Check anti-diagonal (2, 4, 6)
    if (idx == 2 || idx == 4 || idx == 6)
    {
        count = 0;
        if (d_game->board[2] == d_player.mark)
            count++;
        if (d_game->board[4] == d_player.mark)
            count++;
        if (d_game->board[6] == d_player.mark)
            count++;
        if (count == 2)
            return true;
    }

    return false;
}

__device__ bool checkDefense(Game *d_game, int idx, Player d_player)
{
    Player opponent = {-1, d_player.mark == 'X' ? 'O' : 'X', d_player.device_id};
    return checkWin(d_game, idx, opponent);
}

__host__ void printBoard(const Game *game)
{
    std::cout << "\nCurrent board state:" << std::endl;
    std::cout << " " << std::endl;
    for (int i = 0; i < 9; i++)
    {
        std::cout << " " << (game->board[i] == ' ' ? ' ' : game->board[i]) << " ";
        if ((i + 1) % 3 == 0)
        {
            if (i < 8)
                std::cout << std::endl
                          << "-----------" << std::endl;
            else
                std::cout << std::endl;
        }
        else if (i < 8)
        {
            std::cout << "|";
        }
    }
    std::cout << std::endl;
}

__host__ void initializeHostGame(Game *game)
{
    std::random_device rd;
    std::mt19937 gen(rd());

    // Initialize game board
    std::cout << "Initializing game board..." << std::endl;

    for (int i = 0; i < 9; i++)
    {
        game->board[i] = ' ';
    }

    printBoard(game);

    // Initialize game player
    game->current_player = std::uniform_int_distribution<int>(0, 1)(gen);
    std::cout << "First player: " << game->current_player << std::endl;

    game->game_over = false;

    std::cout << "\nGame created successfully!" << std::endl;
}

__host__ Game *allocateGameDeviceMemory()
{
    Game *d_game;
    cudaError_t err;
    err = cudaMalloc(&d_game, sizeof(Game));
    if (err != cudaSuccess)
    {
        std::cerr << "Failed to allocate device memory for game: " << cudaGetErrorString(err) << std::endl;
        return {};
    }
    return d_game;
}

__host__ int *allocateActionsDeviceMemory(int num_cells)
{
    int *d_actions;
    cudaError_t err;
    err = cudaMalloc(&d_actions, num_cells * sizeof(int));
    if (err != cudaSuccess)
    {
        std::cerr << "Failed to allocate device memory for actions: " << cudaGetErrorString(err) << std::endl;
        return {};
    }
    return d_actions;
}

__host__ void copyActionsFromHostToDevice(int *d_actions, int *h_actions, int num_cells)
{
    cudaError_t err;
    err = cudaMemcpy(d_actions, h_actions, num_cells * sizeof(int), cudaMemcpyHostToDevice);
    if (err != cudaSuccess)
    {
        std::cerr << "Failed to copy actions from host to device: " << cudaGetErrorString(err) << std::endl;
    }
}

__host__ void copyActionsFromDeviceToHost(int *h_actions, int *d_actions, int num_cells)
{
    cudaError_t err;
    err = cudaMemcpy(h_actions, d_actions, num_cells * sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess)
    {
        std::cerr << "Failed to copy actions from device to host: " << cudaGetErrorString(err) << std::endl;
    }
}

__host__ void copyGameFromHostToDevice(Game *d_game, Game *h_game)
{
    cudaError_t err;
    err = cudaMemcpy(d_game, h_game, sizeof(Game), cudaMemcpyHostToDevice);
    if (err != cudaSuccess)
    {
        std::cerr << "Failed to copy game from host to device: " << cudaGetErrorString(err) << std::endl;
    }
}

__host__ void copyGameFromDeviceToHost(Game *h_game, Game *d_game)
{
    cudaError_t err;
    err = cudaMemcpy(h_game, d_game, sizeof(Game), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess)
    {
        std::cerr << "Failed to copy game from device to host: " << cudaGetErrorString(err) << std::endl;
    }
}

__host__ void executeKernel(Player player, Game *d_game, int *d_actions, int num_cells)
{
    int threadsPerBlock = num_cells;
    int blocksPerGrid = 1;
    playGame<<<blocksPerGrid, threadsPerBlock>>>(player, d_game, d_actions, num_cells);
}

__host__ void worker(Player player, Game *h_game, int num_cells)
{
    cudaSetDevice(player.device_id);

    int *h_actions;
    cudaMallocHost(&h_actions, num_cells * sizeof(int));
    for (int i = 0; i < num_cells; i++)
    {
        h_actions[i] = 0;
    }
    int *d_actions = allocateActionsDeviceMemory(num_cells);
    copyActionsFromHostToDevice(d_actions, h_actions, num_cells);

    Game *d_game = allocateGameDeviceMemory();
    copyGameFromHostToDevice(d_game, h_game);

    do
    {
        // Wait for this player's turn, but also check if game ended
        while (h_game->current_player != player.id && !h_game->game_over)
        {
            // Wait for the other player to make a move
            // Sleep for a short time to avoid busy waiting
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        // If game ended while waiting, exit
        if (h_game->game_over)
            break;

        copyGameFromHostToDevice(d_game, h_game);
        executeKernel(player, d_game, d_actions, num_cells);
        copyActionsFromDeviceToHost(h_actions, d_actions, num_cells);

        // Process actions and update game state

        std::vector<int> winning_actions;
        std::vector<int> defensive_acitons;
        std::vector<int> valid_actions;

        for (int i = 0; i < num_cells; i++)
        {
            if (h_actions[i] == 2)
            {
                winning_actions.push_back(i);
            }
            else if (h_actions[i] == 1)
            {
                defensive_acitons.push_back(i);
            }
            else if (h_actions[i] == 0)
            {
                valid_actions.push_back(i);
            }
        }

        std::random_device rd;
        std::mt19937 gen(rd());

        if (!winning_actions.empty())
        {
            std::uniform_int_distribution<> dist(0, winning_actions.size() - 1);
            int chosen_action = winning_actions[dist(gen)];
            h_game->board[chosen_action] = player.mark;
            h_game->game_over = true;
            std::cout << "Player " << player.id << " wins!" << std::endl;
        }
        else if (!defensive_acitons.empty())
        {
            std::uniform_int_distribution<> dist(0, defensive_acitons.size() - 1);
            int chosen_action = defensive_acitons[dist(gen)];
            h_game->board[chosen_action] = player.mark;
        }
        else if (!valid_actions.empty())
        {
            std::uniform_int_distribution<> dist(0, valid_actions.size() - 1);
            int chosen_action = valid_actions[dist(gen)];
            h_game->board[chosen_action] = player.mark;
        }

        h_game->current_player = 1 - player.id; // Switch player
        printBoard(h_game);

        // Check if board is full (draw) after the move
        int empty_spaces = 0;
        for (int i = 0; i < num_cells; i++)
        {
            if (h_game->board[i] == ' ')
                empty_spaces++;
        }
        if (empty_spaces == 0 && !h_game->game_over)
        {
            h_game->game_over = true;
            std::cout << "Game is a draw!" << std::endl;
        }
    } while (!h_game->game_over);

    cleanup(d_game, d_actions);
}

__host__ std::tuple<int, int> getBestDevices()
{
    // Choosing Devices
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);

    if (deviceCount < 2)
    {
        std::cerr << "Error: At least 2 CUDA devices are required. Found: " << deviceCount << std::endl;
        exit(1);
    }

    std::vector<size_t> deviceMemorys(deviceCount);

    for (int i = 0; i < deviceCount; i++)
    {
        cudaSetDevice(i);
        size_t free_memory, total_memory;
        cudaMemGetInfo(&free_memory, &total_memory);
        deviceMemorys[i] = free_memory;
    }

    // Sort devices by available memory size and choose the two with the most memory
    std::vector<int> sortedDeviceIndices(deviceCount);
    std::iota(sortedDeviceIndices.begin(), sortedDeviceIndices.end(), 0);
    std::sort(sortedDeviceIndices.begin(), sortedDeviceIndices.end(), [&deviceMemorys](int a, int b)
              { return deviceMemorys[a] > deviceMemorys[b]; });

    std::cout << "Selected devices for players: " << sortedDeviceIndices[0] << " and " << sortedDeviceIndices[1] << std::endl;

    return std::make_tuple(sortedDeviceIndices[0], sortedDeviceIndices[1]);
}

__host__ void cleanup(Game *d_game, int *d_actions)
{
    cudaFree(d_game);
    cudaFree(d_actions);
}

int main(int argc, char *argv[])
{

    auto [deviceIndex1, deviceIndex2] = getBestDevices();
    Player player1{0, 'X', deviceIndex1};
    Player player2{1, 'O', deviceIndex2};

    // Create game

    const int num_cells = 9;

    Game *h_game;
    cudaMallocHost(&h_game, sizeof(Game));
    initializeHostGame(h_game);

    std::thread t0(worker, player1, h_game, num_cells);
    std::thread t1(worker, player2, h_game, num_cells);
    t0.join();
    t1.join();

    std::cout << "Game over. Cleaning up resources..." << std::endl;

    cudaFreeHost(h_game);

    return 0;
}