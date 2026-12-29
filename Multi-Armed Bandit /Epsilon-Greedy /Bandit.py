import numpy as np

class Bandit:
    def __init__(self, q):
        self.q = q
        self.N = 0
        self.Q_estimate = 0
    
    def pull(self):
        return np.random.random() < self.q
        # Insted of this reward, we can use the reward obtained from a normal distribution using the following code:
        # return np.random.randn() + self.q
        # np.random.randn(), [variance = 1, mean =0]
        # np.random.randn() + self.q , [variance = 1, mean = self.q]
        # Using the abow eq. we are using Gaussian distribution with mean 'q' and variance '1'.

        
    def update(self, x):
        reward = x
        self.N += 1
        self.Q_estimate = self.Q_estimate + (1/self.N) * (reward - self.Q_estimate)

