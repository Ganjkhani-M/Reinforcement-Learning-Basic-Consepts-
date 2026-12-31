import numpy as np
import matplotlib.pyplot as plt
import Thompson_Sampling as ts

output = ts.experiment(bandit_probabilities=[0.25, 0.5, 0.75], num_trial=2000)

cumulative_reward = np.cumsum(output['reward'])
win_rate = cumulative_reward / (np.arange(output['num_trial'])+1)

plt.plot(win_rate)
plt.plot(np.ones(output['num_trial'])*np.max(output['bandit_probabilities']))
plt.xlabel('No. of trial')
plt.ylabel('Reward')
plt.title('Thompson Method')
plt.legend()
plt.show()
