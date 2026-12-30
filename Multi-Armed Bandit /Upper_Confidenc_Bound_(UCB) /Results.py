import numpy as np
import matplotlib.pyplot as plt
import UCB

bandit_probabilities=[0.25, 0.5, 0.75]
output = UCB.experiment(bandit_probabilities=bandit_probabilities, num_trial=10000)

cumulative_reward = np.cumsum(output['reward'])
win_rate = cumulative_reward / (np.arange(output['num_trial'])+1)

plt.plot(win_rate)
plt.plot(np.ones(output['num_trial'])*np.max(bandit_probabilities))
plt.title(f'UCB method/ number of tries in each bandit={output['Number of tries']}')
plt.xlabel('No. of trial')
plt.ylabel('Reward')
plt.legend()
plt.show()
