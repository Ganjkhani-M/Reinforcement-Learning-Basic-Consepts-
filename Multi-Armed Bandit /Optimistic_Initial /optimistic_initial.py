import numpy as np
import matplotlib.pyplot as plt
import Bandit


def optimistic_initial(bandit_probabilities, num_trial):
    bandits = [Bandit.Bandit(b) for b in bandit_probabilities]
    initial_value = bandits[0].Q_estimate
    rewards = np.zeros((num_trial))
    
    for i in range(num_trial):
        j = np.argmax([p.Q_estimate for p in bandits])
        
        reward = bandits[j].pull()
        rewards[i] = reward 
        bandits[j].update(x=reward)
        
        
    dic_output ={
        'reward' : rewards,
        'num_trial' : num_trial,
        'bandit_probabilities' : bandit_probabilities,
        'initial_value' : initial_value
    }
    
    return dic_output
