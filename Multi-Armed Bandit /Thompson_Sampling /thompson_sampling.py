import numpy as np
import matplotlib.pyplot as plt
import Bandit
from scipy.stats import beta

def plot(bandits, trial):
    x = np.linspace(0,1,200)
    for b in bandits:
        y = beta.pdf(x, b.a, b.b)
        plt.plot(x,y, label=f'real p:{b.q:.4f}, win_rate={b.a - 1}/{b.N}')
    plt.title(f'Bandit distributions after {trial} trials')
    plt.legend()
    plt.show()
    
def experiment(bandit_probabilities, num_trial):
    bandits = [Bandit.Bandit(p) for p in bandit_probabilities]
    sample_points = [5, 10, 20, 50, 100, 200, 500, 1000, 1500, 1999]
    rewards = np.zeros(num_trial)
    
    for i in range(num_trial):
        # Thompson sampling
        j = np.argmax([b.sample() for b in bandits])
        
        if i in sample_points:
            plot(bandits, i)
            
        reward = bandits[j].pull()
        rewards[i] = reward
        bandits[j].update(x=reward)
        
    dic_output = {
        'reward': rewards,
        'num_trial':num_trial,
        'bandit_probabilities': bandit_probabilities, 
        }
    return dic_output
