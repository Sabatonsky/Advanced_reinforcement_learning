import matplotlib.pyplot as plt
import numpy as np

N = 100
D = 2

X = np.vstack([np.random.randn(N, D) / 2 + i for i in range(1, 4, 2)])
print(X.shape)
Y = np.array([-1] * N + [1] * N)


class SVM:
    def __init__(self, C=1.0):
        self.C = C

    def _objective(self, margins):
        return 0.5 * self.w.dot(self.w) + self.C * np.maximum(0, 1 - margins).sum()

    def fit(self, X, Y, lr=0.1, epochs=200):
        N, D = X.shape
        self.N = N
        self.w = np.random.randn(D) / np.sqrt(D)
        self.b = np.zeros(1)
        print(self.w, self.b)
        costs = []
        for t in range(epochs):
            margins = Y * self._decision_function(X)
            mask = np.where(margins < 1)[0]
            self.w = self.w - lr * (
                self.w - self.C * (Y[mask][:, np.newaxis] * X[mask]).sum(axis=0)
            )
            self.b = self.b + lr * (self.C * Y[mask].sum())
            cost = self._objective(margins)
            cost = 0.5 * np.sum(self.w**2) + self.C * np.sum(
                np.maximum(0, 1 - Y * (X.dot(self.w) + self.b))
            )
            costs.append(cost)
        self.support_ = np.where(Y * self._decision_function(X) <= 1)
        print("num SVs:", len(self.support_))
        print("w:", self.w)
        print("b:", self.b)
        return costs

    def _decision_function(self, X):
        return X.dot(self.w) + self.b

    def predict(self, X):
        return np.sign(self._decision_function(X))


def plot_decision_boundary(model, X, Y, resolution=100, colors=["b", "k", "r"]):
    np.warnings.filterwarnings("ignore")
    fig, ax = plt.subplots()

    x_range = np.linspace(X[:, 0].min(), X[:, 0].max(), resolution)
    y_range = np.linspace(X[:, 1].min(), X[:, 1].max(), resolution)
    grid = [
        [model._decision_function(np.array([[x, y]])) for y in y_range] for x in x_range
    ]
    grid = np.array(grid).reshape(len(x_range), len(y_range))
    ax.contourf(
        x_range,
        y_range,
        grid.T,
        (-1, 0, 1),
        linewidths=(1, 1, 1),
        linestyles=("--", "-", "--"),
        colors=colors,
    )
    ax.scatter(X[:, 0], X[:, 1], c=Y, lw=0, alpha=0.3, cmap="seismic")
    mask = model.support_
    ax.scatter(X[mask][:, 0], X[mask][:, 1], c=Y[mask], cmap="seismic")
    plt.show()


SVM = SVM()
costs = SVM.fit(X, Y)
Yhat = SVM.predict(X)

plt.plot(costs)
plt.show()

plt.scatter(X[:, 0], X[:, 1], c=Y, label="true Y")
plt.legend()
plt.show()

plt.plot(
    [-1, 3], [(-SVM.w[0] * -1 - SVM.b) / SVM.w[1], (-SVM.w[0] * 3 - SVM.b) / SVM.w[1]]
)
plt.scatter(X[:, 0], X[:, 1], c=Yhat, label="predicted Y")
plt.legend()
plt.show()
