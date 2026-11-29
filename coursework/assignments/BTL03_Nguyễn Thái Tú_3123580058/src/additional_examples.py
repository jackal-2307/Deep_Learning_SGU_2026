import argparse
import random

import numpy as np
import torch
from scipy.stats import multivariate_normal
from sklearn import datasets
from sklearn.naive_bayes import GaussianNB
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pytorch_models import GaussianMLP, CnnLSTM


def gaussian_approximation(epochs, hidden_size, seed):
    torch.manual_seed(seed)
    step = 32j
    x1, x2 = np.mgrid[-3.0:3.0:32j, -3.0:3.0:32j]
    train_x = torch.tensor(np.column_stack([x1.ravel(), x2.ravel()]), dtype=torch.float32)
    train_y = torch.tensor(
        multivariate_normal.pdf(train_x.numpy(), mean=[0.0, 0.0], cov=np.diag([1, 1])).reshape(-1, 1),
        dtype=torch.float32,
    )
    test_step = 10j
    tx1, tx2 = np.mgrid[-3.0:3.0:10j, -3.0:3.0:10j]
    test_x = torch.tensor(np.column_stack([tx1.ravel(), tx2.ravel()]), dtype=torch.float32)
    test_y = torch.tensor(
        multivariate_normal.pdf(test_x.numpy(), mean=[0.0, 0.0], cov=np.diag([1, 1])).reshape(-1, 1),
        dtype=torch.float32,
    )
    model = GaussianMLP(hidden_size)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=128, shuffle=True)
    for epoch in range(epochs):
        model.train()
        for inputs, targets in loader:
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        train_error = criterion(model(train_x), train_y).item()
        test_error = criterion(model(test_x), test_y).item()
    print(f"Gaussian approximation hidden={hidden_size}: train MSE={train_error:.6f}, test MSE={test_error:.6f}")


def iris_bayesian():
    iris = datasets.load_iris()
    rng = np.random.default_rng(2018)
    train_indx = rng.choice(len(iris.target), size=90, replace=False)
    test_mask = np.ones(len(iris.target), dtype=bool)
    test_mask[train_indx] = False
    model = GaussianNB()
    model.fit(iris.data[train_indx], iris.target[train_indx])
    predicted = model.predict(iris.data[test_mask])
    accuracy = (predicted == iris.target[test_mask]).mean()
    print(f"Iris Bayesian accuracy: {accuracy:.4f}")


def cnn_lstm_smoke():
    model = CnnLSTM(max_steps=8)
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(2, 8, 28, 28, 1))
    print("CNN+LSTM output shape:", tuple(output.shape))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["gaussian", "iris", "cnn-lstm"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2018)
    args = parser.parse_args()
    if args.task == "gaussian":
        gaussian_approximation(args.epochs, args.hidden_size, args.seed)
    elif args.task == "iris":
        iris_bayesian()
    else:
        cnn_lstm_smoke()
