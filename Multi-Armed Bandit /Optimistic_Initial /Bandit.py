import numpy as np

class Bandit:
    def __init__(self, q):
        self.q = q
        self.N = 1
        self.Q_estimate = 5
        # for the optimistic initial value we consider the self.Q_estimate = big value
    
    def pull(self):
        return np.random.random() < self.q
        
    def update(self, x):
        reward = x
        self.N += 1
        self.Q_estimate = ((self.N-1)*self.Q_estimate+reward) / self.N

        # Note that these two are qual:
        # self.Q_estimate = self.Q_estimate + (1/self.N)*(reward - self.Q_estimate)
        # self.Q_estimate = ((self.N-1)*self.Q_estimate+reward) / self.N
        # based on the second equation in the optimistic initial value method we have to consider the self.N = 1
        # because in case of self.N = 0, the effect of self.Q_estimate at the beginning will be zero
        
