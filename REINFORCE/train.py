import gymnasium as gym
from agent import ReinforceAgent
import config


# Création de l'environnement
env = gym.make(config.ENV_NAME)

# Création de l'agent
agent = ReinforceAgent(
    gamma=config.GAMMA,
    lr=config.LEARNING_RATE,
    n_obs=env.observation_space.shape[0],
    n_hidden=config.HIDDEN_SIZE,
    n_actions=env.action_space.n
)

# Boucle d'entraînement
for episode in range(config.NUM_EPISODES):

    # Réinitialisation de l'environnement
    obs, _ = env.reset()

    episode_reward = 0
    done = False

    while not done:

        # Sélection de l'action
        action = agent.select_action(obs)

        # Exécution de l'action
        obs, reward, terminated, truncated, _ = env.step(action)

        # Stockage de la récompense
        agent.store_reward(reward)

        # Actualisation du score
        episode_reward += reward

        # Vérification de la fin de l'épisode
        done = terminated or truncated

    # Mise à jour de la policy
    loss = agent.learn()

    # Affichage des statistiques
    print(
        f"Episode {episode + 1} | "
        f"Reward {episode_reward:.2f} | "
        f"Loss {loss:.4f}"
    )

# Fermeture de l'environnement
env.close()
