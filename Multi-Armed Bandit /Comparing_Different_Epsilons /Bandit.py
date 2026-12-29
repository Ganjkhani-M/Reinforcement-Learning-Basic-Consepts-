import numpy as np

class Bandit:
    def __init__(self, q):
        self.q = q
        self.N = 0
        self.Q_estimate = 0
    
    def pull(self):
        #return np.random.random() < self.q
        return np.random.randn() + self.q # Gaussian Dis. with variance = 1, and mean = self.q
        
    def update(self, x):
        reward = x
        self.N += 1
        self.Q_estimate = self.Q_estimate + (1/self.N) * (reward - self.Q_estimate)
