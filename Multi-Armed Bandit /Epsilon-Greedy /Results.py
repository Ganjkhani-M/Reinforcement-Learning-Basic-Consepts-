import Bandit
import epsilon_greedy_main as egm
import numpy as np
import matplotlib.pyplot as plt

eps_greedy_output = egm.epsilon_greedy(bandit_probabilities=[0.20, 0.5, 0.75],num_trial=10000, epsilon=0.05)


#let's print the epsilon-greedy results
print(10*'*','Epsilon-Greedy-Results', 10*'*')
print('Total reward earned:', eps_greedy_output['reward'].sum())
print('Overall win rate:', eps_greedy_output['reward'].sum()/eps_greedy_output['num_trial'])
print('No.of explored:', eps_greedy_output['num_explore'])
print('No.of exploit:', eps_greedy_output['num_exploit'])
print('No.of selected optimal bandit:', eps_greedy_output['num_optim'])

# lets plot
cumulative_rewards_eps_greedy = np.cumsum(eps_greedy_output['reward'])
win_rate_eps_greedy = cumulative_rewards_eps_greedy / (np.arange(eps_greedy_output['num_trial'])+1)
plt.plot(win_rate_eps_greedy,label=f'Epsilon-Greedy with Epsilon ={eps_greedy_output['epsilon']}')
plt.plot(np.ones(eps_greedy_output['num_trial'])*np.max(eps_greedy_output['bandit_probabilities']), label='optimal bandit')
plt.xlabel('No. of trial)
plt.ylabel('Reward')
plt.legend()
plt.show()
