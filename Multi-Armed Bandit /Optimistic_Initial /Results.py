import numpy as np
import matplotlib.pyplot as plt
import optimistic_initial as oi

output = oi.optimistic_initial(bandit_probabilities = [0.25, 0.5, 0.75], num_trial=1000)

cumulative_reward = np.cumsum(output['reward'])
win_rate = cumulative_reward / (np.arange(output['num_trial'])+1)
print(np.max(output['bandit_probabilities']))
plt.plot(win_rate)
plt.plot(np.ones(output['num_trial'])*np.max(output['bandit_probabilities']))
plt.title(f'Optimistic initial with initial value={output['initial_value']}')
plt.xlabel('No. of trial')
plt.ylabel('Reward')
plt.legend()
plt.show()
