import Bandit
import greedy_main as gm
import numpy as np
import matplotlib.pyplot as plt

greedy_output = gm.greedy(bandit_probabilities=[0.20, 0.5, 0.75],num_trial=10000)


#let's print the epsilon-greedy results
print(10*'*','Epsilon-Greedy-Results', 10*'*')
print('Total reward earned:', greedy_output['reward'].sum())
print('Overall win rate:', greedy_output['reward'].sum()/greedy_output['num_trial'])
print('No.of selected optimal bandit:', greedy_output['num_optim'])

# lets plot
cumulative_rewards_greedy = np.cumsum(greedy_output['reward'])
win_rate_greedy = cumulative_rewards_greedy / (np.arange(greedy_output['num_trial'])+1)
plt.plot(win_rate_greedy,label=f'Greedy')
plt.plot(np.ones(greedy_output['num_trial'])*np.max(greedy_output['bandit_probabilities']))
plt.legend()
plt.show()
