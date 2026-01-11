import pickle
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from mpi4py import MPI

def run_distributed(is_training=True, render=False):
    # MPI setup
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    env = gym.make("CartPole-v1", render_mode="human" if render and rank == 0 else None)

    # Hyperparameters
    learning_rate_a = 0.1
    discount_factor_g = 0.99
    epsilon = 1.0
    epsilon_decay_rate = 0.0001
    epsilon_min = 0.05
    divisions = 20  
    sync_interval = 5 


    cart_pos = np.linspace(-2.4, 2.4, divisions)
    cart_vel = np.linspace(-4.0, 4.0, divisions)
    pole_angle = np.linspace(-0.209, 0.209, divisions)
    pole_vel = np.linspace(-4.0, 4.0, divisions)

    if is_training:
        # Initialize Q-table: (pos, vel, angle, ang_vel, action)
        q = np.zeros((divisions + 1, divisions + 1, divisions + 1, divisions + 1, env.action_space.n))
    else:
        if rank == 0:
            with open("cartpole_qtable.pkl", "rb") as f:
                q = pickle.load(f)
        else:
            q = None
        q = comm.bcast(q, root=0)

    best_reward = 0
    rewards_per_episode = []
    i = 0
    q_updates = np.zeros_like(q)

    while True:
        state, _ = env.reset()
        
        # Discretize state
        s_idx = (
            np.digitize(state[0], cart_pos),
            np.digitize(state[1], cart_vel),
            np.digitize(state[2], pole_angle),
            np.digitize(state[3], pole_vel)
        )

        terminated = False
        truncated = False
        total_reward = 0

        while not (terminated or truncated):
            if is_training and np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q[s_idx])

            new_state, reward, terminated, truncated, _ = env.step(action)

            # Discretize new state
            ns_idx = (
                np.digitize(new_state[0], cart_pos),
                np.digitize(new_state[1], cart_vel),
                np.digitize(new_state[2], pole_angle),
                np.digitize(new_state[3], pole_vel)
            )

            if is_training:
                # Q-Learning update rule
                max_next_q = np.max(q[ns_idx])
                td_target = reward + discount_factor_g * max_next_q
                td_error = td_target - q[s_idx + (action,)]
                
                q_updates[s_idx + (action,)] += learning_rate_a * td_error
                q[s_idx + (action,)] += learning_rate_a * td_error

            s_idx = ns_idx
            total_reward += reward

        rewards_per_episode.append(total_reward)

        # MPI Synchronization
        if is_training and i % sync_interval == 0 and i > 0:
            # Average the Q-tables across all nodes
            comm.Allreduce(MPI.IN_PLACE, q, op=MPI.SUM)
            q /= size
            q_updates.fill(0)

        # Track global best
        global_best = comm.allreduce(total_reward, op=MPI.MAX)
        if global_best > best_reward:
            best_reward = global_best
            if is_training and rank == 0:
                with open("cartpole_qtable.pkl", "wb") as f:
                    pickle.dump(q, f)

        # Logging
        if rank == 0 and is_training and i % 100 == 0 and i > 0:
            avg_reward = np.mean(rewards_per_episode[-100:])
            print(f"Node 0 | Ep: {i} | Avg: {avg_reward:.1f} | Best: {best_reward} | Eps: {epsilon:.2f}")
            
            # Simple plot update
            plt.figure(1)
            plt.clf()
            plt.plot(rewards_per_episode)
            plt.savefig("cartpole_progress.png")

        if best_reward >= 500:
            if rank == 0: print("Goal Reached!")
            break

        epsilon = max(epsilon - epsilon_decay_rate, epsilon_min)
        i += 1

    env.close()

if __name__ == "__main__":
    # 1. Train first (Uncomment this line to train)
    run_distributed(is_training=True, render=False)

    # 2. Then Test (Uncomment this line to watch)
    # run_distributed(is_training=False, render=True)
