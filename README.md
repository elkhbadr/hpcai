# hpcai

This is the report for the hpcai lab, by El-Khoundafi Badr

This project implements a **Q-learning** agent to solve the classic `CartPole-v1` environment using **Gymnasium**. It features a comparison between **Sequential (Single-Node)** training and **Distributed (2 Nodes)**.

## Project Structure

* `agent.py` - Standard Q-learning implementation (Single Node) with file logging.
* `agent2.py` - Distributed Q-learning implementation using `mpi4y`.
* `cartpole_progress.png` - Progress graph for the Single Node implementation.
* `cartpole_progress2.png` - Progress graph for the 2 Node implementation.


### The Problem: CartPole-v1

The CartPole environment consists of a pole attached by an un-actuated joint to a cart, which moves along a frictionless track. The system is controlled by applying a force of +1 or -1 to the cart.

* **Goal:** Prevent the pole from falling over.
* **Termination:** The episode ends if the pole angle is > 12° (0.2095 rad), the cart position is outside ±2.4 units, or the episode length exceeds 500 steps.
* **Reward:** +1 for every timestep the pole remains upright.

### The Challenge

Standard Q-Learning works on *discrete* states (like a grid). However, CartPole provides *continuous* observations (e.g., pole angle = 0.01234...). To apply Q-Learning, we must bridge this gap using **Discretization**, converting continuous sensor data into "bins" or "buckets."


### State Space Discretization

The CartPole observation vector contains 4 variables:

1. Cart Position ()
2. Cart Velocity ()
3. Pole Angle ()
4. Pole Angular Velocity ()

We discretize each variable into fixed bins. For this project, we used **20 bins** per variable.

### Distributed Learning with MPI

To accelerate training, we utilized **MPI (Message Passing Interface)** via the `mpi4py` library. The architecture follows a **Synchronous Parallel** pattern:

1. **Initialization:** The `COMM_WORLD` communicator is established. One "Master" node (Rank 0) and  one "Worker" node are initialized with identical Q-Tables.
2. **Independent Exploration:** Each node runs a simulation of the environment independently. They explore different paths because they use different random seeds.
3. **Synchronization (Allreduce):** Every 5 episodes, all nodes pause. The `Allreduce` operation is triggered to sum the Q-Tables from all nodes and then divide by the number of nodes.
* *Result:* Every node instantly "learns" what the other nodes discovered.
* *Mathematical Effect:* This approximates running a single agent for  Steps, but allows for wider exploration of the state space simultaneously.

## Experimental Setup

### Hyperparameters

The following hyperparameters were tuned for stability:

| Parameter | Value |
| --- | --- |
| **Learning Rate ()** | 0.1 |
| **Discount ()** | 0.99 |
| **Epsilon Start** | 1.0 |
| **Epsilon Decay** | 0.0001 |
| **Epsilon Minx** | 0.05 |
| **Divisions (Bins)** | 20 |


## Results and Analysis

### Training Performance (1 Node)

The single-node agent typically solves the environment (reaching 500 reward) in approximately **26.852 seconds** (8284 episodes). The learning curve shows a classic exponential growth: slow start (exploration) followed by a rapid rise in score as the optimal policy is found.

### Distributed Speedup (2 Nodes)

When running with `mpirun -np 2`:

* **Wall-clock Time:** 37.461 seconds.

**Observation:**
We observed that the 2 nodes implementations takes more time than the single node implementation. For small environments like CartPole, the computation is so fast that the network communication becomes a bottleneck.


## Discussion


Distributed computing is not magic. It introduces latency.

* **Computation (Game Physics):** Very fast (Microseconds).
* **Communication (MPI Sync):** Relatively slow (Milliseconds).
Because CartPole is computationally cheap, the ratio of work-to-communication is low. This suggests that MPI is better suited for "heavy" environments (like 3D image processing) rather than simple physics simulations.
