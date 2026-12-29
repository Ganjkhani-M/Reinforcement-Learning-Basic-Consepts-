import Bandit
import comparing_different_epsilons as cde
import numpy as np
import matplotlib.pyplot as plt


num_trial=10000
m1, m2, m3 = 1.5, 2.5, 3.5
output1 = cde.epsilon_greedy_different_epsilon(m1 = m1, m2 =m2,m3 = m3,num_trial=num_trial, epsilon=0.1)
output2 = cde.epsilon_greedy_different_epsilon(m1 =m1, m2 =m2,m3 =m3,num_trial=num_trial, epsilon=0.05)
output3 = cde.epsilon_greedy_different_epsilon(m1 =m1, m2 =m2,m3 =m3,num_trial=num_trial, epsilon=0.01)


# lets plot
cumulative_rewards1 = np.cumsum(output1['reward'])
cumulative_rewards2 = np.cumsum(output2['reward'])
cumulative_rewards3 = np.cumsum(output3['reward'])

win_rate1 = cumulative_rewards1 / (np.arange(output1['num_trial'])+1)
win_rate2 = cumulative_rewards2 / (np.arange(output2['num_trial'])+1)
win_rate3 = cumulative_rewards3 / (np.arange(output3['num_trial'])+1)

plt.plot(win_rate1,label=f'Epsilon_Greedy with Epsilon {output1['epsilon']}')
plt.plot(win_rate2,label=f'Epsilon_Greedy with Epsilon {output2['epsilon']}')
plt.plot(win_rate3,label=f'Epsilon_Greedy with Epsilon {output3['epsilon']}')


plt.plot(np.ones(output1['num_trial'])*output1['m1'])
plt.plot(np.ones(output1['num_trial'])*output1['m2'])
plt.plot(np.ones(output1['num_trial'])*output1['m3'])
plt.xscale('log')
plt.xlabel('No. of trial')
plt.ylabel('Reward')
plt.title('"log" scale')
plt.legend()
plt.show()
