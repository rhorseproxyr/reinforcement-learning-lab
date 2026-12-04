import torch
import torch.optim as optim
import torch.nn.functional as F

from torch.distributions import Categorical

from networks import PolicyNetwork, ValueNetwork
from config import *


class ReinforceBaselineAgent:

    def __init__(self, state_dim, action_dim):

        # Initialisation des réseaux
        self.actor = PolicyNetwork(state_dim, action_dim)
        self.critic = ValueNetwork(state_dim)

        # Optimiseurs
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=ACTOR_LR
        )

        self.critic_optimizer = optim.Adam(
            self.critic.parameters(),
            lr=CRITIC_LR
        )

        self.gamma = GAMMA

        # Mémoire de l'épisode
        self.log_probs = []
        self.rewards = []
        self.values = []

    def select_action(self, state):

        state = torch.as_tensor(
            state,
            dtype=torch.float32
        )

        # L'Actor génère les logits
        logits = self.actor(state)

        # Création de la distribution
        dist = Categorical(logits=logits)

        # Sélection de l'action
        action = dist.sample()

        # Estimation du Critic
        value = self.critic(state)

        # Stockage des informations
        self.log_probs.append(dist.log_prob(action))
        self.values.append(value)

        return action.item()

    def compute_returns(self):

        returns = []

        G = 0

        # Calcul des retours actualisés
        for reward in reversed(self.rewards):

            G = reward + self.gamma * G

            returns.append(G)

        returns.reverse()

        return torch.tensor(
            returns,
            dtype=torch.float32
        )

    def learn(self):

        # Calcul des retours
        returns = self.compute_returns()

        # Conversion des listes en tenseurs
        log_probs = torch.stack(self.log_probs)
        values = torch.stack(self.values)

        # Calcul de l'avantage
        advantages = returns - values

        # Loss de l'Actor
        actor_loss = -(
            log_probs * advantages.detach()
        ).sum()

        # Loss du Critic
        critic_loss = F.mse_loss(values, returns)

        # Mise à jour de l'Actor
        self.actor_optimizer.zero_grad()

        actor_loss.backward()

        self.actor_optimizer.step()

        # Mise à jour du Critic
        self.critic_optimizer.zero_grad()

        critic_loss.backward()

        self.critic_optimizer.step()

        # Nettoyage de la mémoire
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()

        return actor_loss.item(), critic_loss.item()
