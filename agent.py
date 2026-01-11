import pickle
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import os
import time

def run(is_training=True, render=False):

    env = gym.make("CartPole-v1", render_mode="human" if render else None)

    # hyperparameters
    learning_rate_a = 0.1
    discount_factor_g = 0.99
    epsilon = 1
    epsilon_decay_rate = 0.0001    
    epsilon_min = 0.05
    divisions = 20
    
    # Position: Limit is +/- 2.4
    pos_space = np.linspace(-2.4, 2.4, divisions)
    
    # Velocity: Theoretically infinite, but usually stays within +/- 4
    vel_space = np.linspace(-4, 4, divisions)
    
    # Angle: +/- 12 degrees
    ang_space = np.linspace(-0.2095, 0.2095, divisions)
    
    # Angular Velocity: Theoretically infinite, but usually within +/- 4
    ang_vel_space = np.linspace(-4, 4, divisions)

    if is_training:
        # Initialize Q-table: 4 dimensions + action dimension
        q = np.zeros(
            (
                len(pos_space) + 1,
                len(vel_space) + 1,
                len(ang_space) + 1,
                len(ang_vel_space) + 1,
                env.action_space.n,
            )
        )
    else:
        # Load Q-table
        if os.path.exists("cartpole.pkl"):
            f = open("cartpole.pkl", "rb")
            q = pickle.load(f)
            f.close()
        else:
            print("Error: No cartpole found")
            return

    best_reward = 0
    rewards_per_episode = []
    i = 0

    while True:
        state = env.reset()[0]
        
        s_idx = (
            np.digitize(state[0], pos_space),
            np.digitize(state[1], vel_space),
            np.digitize(state[2], ang_space),
            np.digitize(state[3], ang_vel_space)
        )

        terminated = False
        truncated = False
        rewards = 0

        while not (terminated or truncated):
            if is_training and np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q[s_idx])

            new_state, reward, terminated, truncated, _ = env.step(action)

            ns_idx = (
                np.digitize(new_state[0], pos_space),
                np.digitize(new_state[1], vel_space),
                np.digitize(new_state[2], ang_space),
                np.digitize(new_state[3], ang_vel_space)
            )

            if is_training:
                max_future_q = np.max(q[ns_idx])
                current_q = q[s_idx + (action,)]
                
                new_q = current_q + learning_rate_a * (
                    reward + discount_factor_g * max_future_q - current_q
                )
                q[s_idx + (action,)] = new_q

            s_idx = ns_idx
            rewards += reward

        # Check for new best reward
        if rewards > best_reward:
            best_reward = rewards
            if is_training:
                f = open("cartpole.pkl", "wb")
                pickle.dump(q, f)
                f.close()

        rewards_per_episode.append(rewards)

        # Print stats every 100 episodes
        if is_training and i > 0 and i % 100 == 0:
            mean_reward = np.mean(rewards_per_episode[-100:])
            print(f"Episode: {i}, Eps: {epsilon:.2f}, Best: {best_reward}, Mean: {mean_reward:.1f}")

            # Save progress graph
            plt.clf() 
            plt.plot(rewards_per_episode)
            plt.ylabel('Reward')
            plt.xlabel('Episode')
            plt.savefig("cartpole_progress.png")

        elif not is_training:
            print(f"Episode: {i} Rewards: {rewards:.1f}")
            time.sleep(0.05) 

        # Check if solved
        if best_reward >= 500: # 500 is the max steps for v1
            print(f"Solved at episode {i}!")
            if is_training:
                f = open("cartpole.pkl", "wb")
                pickle.dump(q, f)
                f.close()
            break
            
        # Stop training if we just want to run for a fixed amount
        if is_training and i >= 20000:
            print("Reached max episodes.")
            break

        epsilon = max(epsilon - epsilon_decay_rate, epsilon_min)
        i += 1

    env.close()

if __name__ == "__main__":
    
    # 1. Train first (Uncomment this line to train)
    run(is_training=True, render=False)

    # 2. Then Test (Uncomment this line to watch)
    # run(is_training=False, render=True)
