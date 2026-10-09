import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from util import get_xor, get_clouds, get_donut, get_spiral, plot_decision_boundary
from datetime import datetime

N = 100
D = 2

X = np.vstack([np.random.randn(N, D) / 2 + i for i in range(1, 4, 2)])
print(X.shape)
Y = np.array([-1] * N + [1] * N)

def linear(X1, X2, gamma=None):
    return X1.dot(X2.T)

def rbf(X1, X2, gamma=None):
    #gamma is precision or inverse variance.
    if gamma is None:
        gamma = 1.0 / X1.shape[-1] # 1/D
    #all this done just to align X1 and X2 to certain dims. Formula is the same.
    if np.ndim(X1) == 1 and np.ndim(X2) == 1:
        result = np.exp(-gamma * np.linalg.norm(X1 - X2)**2)
    elif (np.ndim(X1) > 1 and np.ndim(X2) == 1) or (np.ndim(X1) == 1 and np.ndim(X2) > 1):
        result = np.exp(-gamma * np.linalg.norm(X1 - X2, axis=1)**2)
    elif np.ndim(X1) > 1 and np.ndim(X2) > 1:
        result = np.exp(-gamma * np.linalg.norm(X1[:, np.newaxis] - X2[np.newaxis, :], axis = 2)**2)
    return result

def sigmoid(X1, X2, gamma = 0.05, c=1):
    return np.tanh(gamma * X1.dot(X2.T) + c)


class SVM:
    def __init__(self, kernel, C=1.0):
        self.kernel = kernel
        self.C = C


    def _objective(self):
        return np.sum(self.alphas) - 0.5 * np.sum(self.YYK * np.outer(self.alphas, self.alphas))

    def fit(self, X, Y, lr=0.1, n_iters=200):
        self.N = X.shape[0]
        self.Xtrain = X
        self.Ytrain = Y
        self.alphas = np.random.random(self.N)
        self.b = 0

        #kernel matrix
        self.K = self.kernel(X, X)
        self.YY = np.outer(Y, Y)
        self.YYK = self.K * self.YY

        #gradient ascent
        costs = []
        for t in range(n_iters):
            cost = self._objective()
            costs.append(cost)
            grad = np.ones(self.N) - self.YYK.dot(self.alphas)
            self.alphas += lr * grad

            #clip
            self.alphas[self.alphas < 0] = 0
            self.alphas[self.alphas > self.C] = self.C

        #distribution of bs
        #calculate bs only for alphas that do not violate TTK
        idx = np.where((self.alphas > 0) & (self.alphas < self.C))[0]
        bs = Y[idx] - (self.alphas * Y).dot(self.kernel(X, X[idx]))
        self.b = np.mean(bs)

        plt.plot(costs)
        plt.title("loss per iteration")
        plt.show()

    def _decision_function(self, X):
        return (self.alphas * self.Ytrain).dot(self.kernel(self.Xtrain, X)) + self.b

    def predict(self, X):
        return np.sign(self._decision_function(X))

    def score(self, X, Y):
        P = self.predict(X)
        return np.mean(Y == P)

def medical():
    data = load_breast_cancer()
    X, Y = data.data, data.target
    Xtrain, Xtest, Ytrain, Ytest = train_test_split(X, Y, test_size = 0.33)

def medical_sigmoid():
    data = load_breast_cancer()
    X, Y = data.data, data.target
    Xtrain, Xtest, Ytrain, Ytest = train_test_split(X, Y, test_size = 0.33)
    return Xtrain, Xtest, Ytrain, Ytest, sigmoid, 1e-3, 200

def xor():
    X, Y = get_xor()
    Xtrain, Xtest, Ytrain, Ytest = train_test_split(X, Y, test_size = 0.33)
    kernel = lambda X1, X2: rbf(X1, X2, gamma=5.)
    return Xtrain, Xtest, Ytrain, Ytest, kernel, 1e-2, 300

def donut():
    X, Y = get_donut()
    Xtrain, Xtest, Ytrain, Ytest = train_test_split(X, Y, test_size = 0.33)
    kernel = lambda X1, X2: rbf(X1, X2, gamma=5.)
    return Xtrain, Xtest, Ytrain, Ytest, kernel, 1e-2, 300

def spiral():
    X, Y = get_spiral()
    Xtrain, Xtest, Ytrain, Ytest = train_test_split(X, Y, test_size = 0.33)
    kernel = lambda X1, X2: rbf(X1, X2, gamma=5.)
    return Xtrain, Xtest, Ytrain, Ytest, kernel, 1e-2, 300

def clouds():
    X, Y = get_clouds()
    Xtrain, Xtest, Ytrain, Ytest = train_test_split(X, Y, test_size = 0.33)
    return Xtrain, Xtest, Ytrain, Ytest, linear, 1e-5, 400

if __name__ == '__main__':
   Xtrain, Xtest, Ytrain, Ytest, kernel, lr, n_iters = donut()
   print("Possible labels:", set(Ytrain))

   Ytrain[Ytrain == 0] = -1
   Ytest[Ytest == 0] = -1

   scaler = StandardScaler()
   Xtrain = scaler.fit_transform(Xtrain)
   Xtest = scaler.transform(Xtest)

   model = SVM(kernel=kernel, C=1.0)

   t0 = datetime.now()
   model.fit(Xtrain, Ytrain, lr=lr, n_iters=n_iters)
   print("train duration:", datetime.now() - t0)
   t0 = datetime.now()
   print("train score:", model.score(Xtrain, Ytrain), "duration:", datetime.now() - t0)
   t0 = datetime.now()
   print("test score:", model.score(Xtest, Ytest), "duration:", datetime.now() - t0)

   if Xtrain.shape[1] == 2:
       plot_decision_boundary(model)
