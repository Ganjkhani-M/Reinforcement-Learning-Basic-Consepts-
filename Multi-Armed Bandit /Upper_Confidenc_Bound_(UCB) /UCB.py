import numpy as np
import Bandit

def ucb(mean, n, nj):
    return mean + np.sqrt(2*np.log(n)/nj)
    # The first section is for exploitation
    # The second term is for exploration, we can alter the 2 for different exploration

def experiment(bandit_probabilities, num_trial):
    bandits = [Bandit.Bandit(b) for b in bandit_probabilities]
    rewards = np.empty(num_trial)
    total_plays = 0
    
    # initialization: play each bandit once
    for j in range(len(bandits)):
        reward = bandits[j].pull()
        total_plays += 1
        bandits[j].update(x=reward)
    
    for i in range(num_trial):
        j = np.argmax([ucb(b.Q_estimate, total_plays, b.N)  for b in bandits])
        reward = bandits[j].pull()
        total_plays += 1
        bandits[j].update(x=reward)
        
        rewards[i] = reward
        
    
    dic_output = {
            'reward': rewards, 
            'bandit_probabilities' : bandit_probabilities, 
            'num_trial' : num_trial,
            'total_plays' : total_plays, 
            'Number of tries': [bandits[0].N, bandits[1].N, bandits[2].N]
        }
        
    return dic_output
        
    
