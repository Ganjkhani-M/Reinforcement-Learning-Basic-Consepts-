import Bandit
import numpy as np
import matplotlib.pyplot as plt

def greedy(bandit_probabilities, num_trial):
    bandits = [ Bandit.Bandit(q) for q in bandit_probabilities]
    rewards = np.zeros((num_trial))
    optim_j = np.argmax(bandit_probabilities)
    num_optim = 0
    
    for i in range(num_trial):
        j = np.argmax([b.Q_estimate for b in bandits])
        
        if j == optim_j: num_optim += 1
        
        reward = bandits[j].pull()
        rewards[i] = reward
        bandits[j].update(x=reward)
        
    dic_output = {
        'reward' : rewards,
        'num_optim' : num_optim,
        'num_trial' : num_trial,
        'bandit_probabilities' : bandit_probabilities
        
    }
    
    return dic_output
    
        
