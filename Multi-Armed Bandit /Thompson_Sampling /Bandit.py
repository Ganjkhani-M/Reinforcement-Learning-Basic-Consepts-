import numpy as np
from scipy.stats import beta

class Bandit:
    def __init__(self, q):
        self.q = q
        self.N = 0
        self.a = 1
        self.b = 1
    
    def pull(self):
        return np.random.random() < self.q
        
    def sample(self):
        return np.random.beta(self.a, self.b)
        
    def update(self, x):
        reward = x
        self.N += 1
        self.a += x
        self.b += 1-x
