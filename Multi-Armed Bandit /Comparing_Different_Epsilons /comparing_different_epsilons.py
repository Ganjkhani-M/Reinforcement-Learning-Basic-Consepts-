import numpy as np 
import matplotlib.pyplot as plt
import Bandit

def epsilon_greedy_different_epsilon(m1,m2,m3, num_trial, epsilon):
    means = np.array([m1,m2,m3])
    bandits = [Bandit.Bandit(m) for m in means]
    rewards = np.zeros((num_trial))
    optim_j = np.argmax(means)
    count_suboptimal = 0
    
    for i in range(num_trial):
        p = np.random.random()
        if p<epsilon:
            j = np.random.randint(len(means))
        else:
            j = np.argmax([b.Q_estimate for b in bandits])
        
        if j == optim_j: count_suboptimal +=1
        
        reward = bandits[j].pull()
        rewards[i] = reward 
        bandits[j].update(x=reward)
        
    dic_output = {
        'reward' : rewards,
        'num_optim' : count_suboptimal,
        'num_trial' : num_trial,
        'm1' : m1,
        'm2' : m2,
        'm3' : m3,
        'epsilon' : epsilon
        
    }
    
    return dic_output
            
        
    
    
