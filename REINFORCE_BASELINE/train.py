import gymnasium as gym
import numpy as np

from collections import deque

from agent import ReinforceBaselineAgent
from config import *


def train():

    env = gym.make(ENV_NAME)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = ReinforceBaselineAgent(
        state_dim,
        action_dim
    )

    scores = deque(maxlen=100)

    for episode in range(1, EPISODES + 1):

        state, _ = env.reset()

        total_reward = 0

        while True:

            # Sélection de l'action
            action = agent.select_action(state)

            # Interaction avec l'environnement
            next_state, reward, terminated, truncated, _ = env.step(
                action
            )

            # Stockage de la récompense
            agent.rewards.append(reward)

            total_reward += reward

            state = next_state

            if terminated or truncated:
                break

        # Apprentissage à la fin de l'épisode
        actor_loss, critic_loss = agent.learn()

        scores.append(total_reward)

        print(
            f"Episode {episode} | "
            f"Reward {total_reward:.2f} | "
            f"Mean100 {np.mean(scores):.2f} | "
            f"Actor Loss {actor_loss:.2f} | "
            f"Critic Loss {critic_loss:.2f}"
        )

    env.close()


if __name__ == "__main__":
    train()
