import numpy as np

class Bandit:
    def __init__(self,q):
        self.N = 0
        self.Q_estimate = 0
        self.q = q
        
    def pull(self):
        return np.random.random() < self.q
        
    def update(self, x):
        reward = x
        self.N += 1
        self.Q_estimate = ((self.N-1)*self.Q_estimate + reward)/ self.N
