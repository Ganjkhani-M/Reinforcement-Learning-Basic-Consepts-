
import Bandit
import matplotlib.pyplot as plt
import numpy as np

def epsilon_greedy(bandit_probabilities,num_trial, epsilon):
    bandits = [ Bandit.Bandit(b) for b in bandit_probabilities]
    rewards = np.zeros((num_trial))
    num_explore = 0
    num_exploit = 0
    num_optim = 0
    optim_j = np.argmax([b.q for b in bandits])
    
    for i in range(num_trial):
        if np.random.random() < epsilon:
            num_explore += 1
            j = np.random.randint(len(bandits))
        else:
            num_exploit += 1
            j = np.argmax([b.Q_estimate for b in bandits])
            
        if j == optim_j: num_optim += 1
        
        reward = bandits[j].pull()
        rewards[i] = reward 
        bandits[j].update(reward)

        dic_output = {
            'reward': rewards,
            'num_explore' : num_explore, 
            'num_exploit' : num_exploit,
            'num_optim' : num_optim,
            'num_trial' : num_trial,
            'bandit_probabilities' : bandit_probabilities, 
            'epsilon' : epsilon
        }
        
    return dic_output
            
    
