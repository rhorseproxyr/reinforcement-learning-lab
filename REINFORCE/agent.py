import torch
import torch.optim as optim

from torch.distributions import Categorical
from network import Network
import config

class ReinforceAgent:

    def __init__(self, gamma, lr, n_obs, n_hidden, n_actions):

        self.gamma = gamma

        self.policy = Network(n_obs, n_hidden, n_actions)

        self.optimizer = optim.Adam(
            self.policy.parameters(),
            lr=lr
        )

        self.log_probs = []
        self.rewards = []

    def select_action(self, state):
        state_tensor = torch.tensor(state, dtype=torch.float32)
    
        logits = self.policy(state_tensor)
    
        dist = Categorical(logits=logits)
    
        action = dist.sample()
    
        self.log_probs.append(dist.log_prob(action))
    
        return action.item()

    def store_reward(self, reward):
        self.rewards.append(reward)

    def compute_returns(self):
    
        G = 0
        returns = []
    
        for reward in reversed(self.rewards):
            G = reward + self.gamma * G
            returns.insert(0, G)

        return torch.tensor(returns, dtype=torch.float32)

    def learn(self):
    
        # Récupération des retours actualisés
        returns_tensor = self.compute_returns()
    
        # Regroupement des log-probabilités
        logprob_tensor = torch.stack(self.log_probs)
    
        # Calcul de la loss REINFORCE
        loss = -(returns_tensor * logprob_tensor).sum()
    
        # Réinitialisation des gradients
        self.optimizer.zero_grad()
    
        # Calcul des gradients
        loss.backward()
    
        # Modification des poids
        self.optimizer.step()
    
        # Nettoyage des données de l'épisode
        self.rewards.clear()
        self.log_probs.clear()
    
        # Conversion en nombre Python pour les statistiques
        return loss.item()
