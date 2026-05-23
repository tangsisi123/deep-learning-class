# 旧版runner
import numpy as np
import os
from tqdm import tqdm

class RunnerM():
    """
    This is an exmaple to train, evaluate, save, load the model. However, some of the function calling may not be correct 
    due to the different implementation of those models.
    """
    def __init__(self, model, optimizer, metric, loss_fn, batch_size=32, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metric = metric
        self.scheduler = scheduler
        self.batch_size = batch_size

        self.train_scores = []
        self.dev_scores = []
        self.train_loss = []
        self.dev_loss = []

    def train(self, train_set, dev_set, **kwargs):

        num_epochs = kwargs.get("num_epochs", 0)
        log_iters = kwargs.get("log_iters", 100)
        save_dir = kwargs.get("save_dir", "best_model")

        if not os.path.exists(save_dir):
            os.mkdir(save_dir)

        best_score = 0

        for epoch in range(num_epochs):
            X, y = train_set

            assert X.shape[0] == y.shape[0]

            idx = np.random.permutation(range(X.shape[0]))

            X = X[idx]
            y = y[idx]

            for iteration in range(int(X.shape[0] / self.batch_size) + 1):
                train_X = X[iteration * self.batch_size : (iteration+1) * self.batch_size]
                train_y = y[iteration * self.batch_size : (iteration+1) * self.batch_size]

                logits = self.model(train_X)
                trn_loss = self.loss_fn(logits, train_y)
                self.train_loss.append(trn_loss)
                
                trn_score = self.metric(logits, train_y)
                self.train_scores.append(trn_score)

                # the loss_fn layer will propagate the gradients.
                self.loss_fn.backward()

                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                
                dev_score, dev_loss = self.evaluate(dev_set)
                self.dev_scores.append(dev_score)
                self.dev_loss.append(dev_loss)

                if (iteration) % log_iters == 0:
                    print(f"epoch: {epoch}, iteration: {iteration}")
                    print(f"[Train] loss: {trn_loss}, score: {trn_score}")
                    print(f"[Dev] loss: {dev_loss}, score: {dev_score}")

            if dev_score > best_score:
                save_path = os.path.join(save_dir, 'best_model.pickle')
                self.save_model(save_path)
                print(f"best accuracy performence has been updated: {best_score:.5f} --> {dev_score:.5f}")
                best_score = dev_score
        self.best_score = best_score

    def evaluate(self, data_set):
        X, y = data_set
        logits = self.model(X)
        loss = self.loss_fn(logits, y)
        score = self.metric(logits, y)
        return score, loss
    
    def save_model(self, save_path):
        self.model.save_model(save_path)


# 旧版plot
# plot the score and loss
import matplotlib.pyplot as plt

colors_set = {'Kraftime' : ('#E3E37D', '#968A62')}

def plot(runner, axes, set=colors_set['Kraftime']):
    train_color = set[0]
    dev_color = set[1]
    
    epochs = [i for i in range(len(runner.train_scores))]
    # 绘制训练损失变化曲线
    axes[0].plot(epochs, runner.train_loss, color=train_color, label="Train loss")
    # 绘制评价损失变化曲线
    axes[0].plot(epochs, runner.dev_loss, color=dev_color, linestyle="--", label="Dev loss")
    # 绘制坐标轴和图例
    axes[0].set_ylabel("loss")
    axes[0].set_xlabel("iteration")
    axes[0].set_title("")
    axes[0].legend(loc='upper right')
    # 绘制训练准确率变化曲线
    axes[1].plot(epochs, runner.train_scores, color=train_color, label="Train accuracy")
    # 绘制评价准确率变化曲线
    axes[1].plot(epochs, runner.dev_scores, color=dev_color, linestyle="--", label="Dev accuracy")
    # 绘制坐标轴和图例
    axes[1].set_ylabel("score")
    axes[1].set_xlabel("iteration")
    axes[1].legend(loc='lower right')
    
    
    
    
    
    
    
# 新版 runner
import numpy as np
import os
from tqdm import tqdm

class RunnerM():
    """
    This is an exmaple to train, evaluate, save, load the model. However, some of the function calling may not be correct 
    due to the different implementation of those models.
    """
    def __init__(self, model, optimizer, metric, loss_fn, batch_size=32, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metric = metric
        self.scheduler = scheduler
        self.batch_size = batch_size

        self.train_scores = []
        self.dev_scores = []
        self.train_loss = []
        self.dev_loss = []

    def train(self, train_set, dev_set, **kwargs):

        num_epochs = kwargs.get("num_epochs", 0)
        log_iters = kwargs.get("log_iters", 100)
        save_dir = kwargs.get("save_dir", "best_model")

        if not os.path.exists(save_dir):
            os.mkdir(save_dir)

        best_score = 0

        for epoch in range(num_epochs):
            X, y = train_set

            assert X.shape[0] == y.shape[0]

            idx = np.random.permutation(range(X.shape[0]))

            X = X[idx]
            y = y[idx]

            num_iterations = int(np.ceil(X.shape[0] / self.batch_size))

            for iteration in range(num_iterations):
                train_X = X[iteration * self.batch_size : (iteration + 1) * self.batch_size]
                train_y = y[iteration * self.batch_size : (iteration + 1) * self.batch_size]

                if train_X.shape[0] == 0:
                    continue

                logits = self.model(train_X)
                trn_loss = self.loss_fn(logits, train_y)
                self.train_loss.append(trn_loss)

                trn_score = self.metric(logits, train_y)
                self.train_scores.append(trn_score)

                self.loss_fn.backward()

                self.optimizer.step()

                if self.scheduler is not None:
                    self.scheduler.step()

                # Only evaluate occasionally, not every iteration
                if iteration % log_iters == 0:
                    dev_score, dev_loss = self.evaluate(dev_set)
                    self.dev_scores.append(dev_score)
                    self.dev_loss.append(dev_loss)

                    print(f"epoch: {epoch}, iteration: {iteration}")
                    print(f"[Train] loss: {trn_loss}, score: {trn_score}")
                    print(f"[Dev] loss: {dev_loss}, score: {dev_score}")

                    if dev_score > best_score:
                        save_path = os.path.join(save_dir, 'best_model.pickle')
                        self.save_model(save_path)
                        print(f"best accuracy performence has been updated: {best_score:.5f} --> {dev_score:.5f}")
                        best_score = dev_score

        self.best_score = best_score


    def evaluate(self, data_set):
        X, y = data_set

        total_loss = 0.0
        total_score = 0.0
        total_num = 0

        num_iterations = int(np.ceil(X.shape[0] / self.batch_size))

        for iteration in range(num_iterations):
            batch_X = X[iteration * self.batch_size : (iteration + 1) * self.batch_size]
            batch_y = y[iteration * self.batch_size : (iteration + 1) * self.batch_size]

            if batch_X.shape[0] == 0:
                continue

            logits = self.model(batch_X)
            loss = self.loss_fn(logits, batch_y)
            score = self.metric(logits, batch_y)

            batch_size = batch_X.shape[0]

            total_loss += loss * batch_size
            total_score += score * batch_size
            total_num += batch_size

        avg_loss = total_loss / total_num
        avg_score = total_score / total_num

        return avg_score, avg_loss

    
    def save_model(self, save_path):
        self.model.save_model(save_path)
        
        
        
        
        
        
        
# 新版plot
# plot the score and loss
import matplotlib.pyplot as plt
import numpy as np

colors_set = {'Kraftime' : ('#E3E37D', '#968A62')}

def plot(runner, axes, set=colors_set['Kraftime']):
    train_color = set[0]
    dev_color = set[1]

    # x-axis for training curves
    train_loss_x = np.arange(len(runner.train_loss))
    train_score_x = np.arange(len(runner.train_scores))

    # x-axis for dev curves
    # dev is evaluated less frequently, so we spread dev points across the training iterations
    if len(runner.dev_loss) > 0:
        dev_loss_x = np.linspace(
            0,
            len(runner.train_loss) - 1,
            len(runner.dev_loss)
        )
    else:
        dev_loss_x = []

    if len(runner.dev_scores) > 0:
        dev_score_x = np.linspace(
            0,
            len(runner.train_scores) - 1,
            len(runner.dev_scores)
        )
    else:
        dev_score_x = []

    # plot loss curve
    axes[0].plot(
        train_loss_x,
        runner.train_loss,
        color=train_color,
        label="Train loss"
    )

    if len(runner.dev_loss) > 0:
        axes[0].plot(
            dev_loss_x,
            runner.dev_loss,
            color=dev_color,
            linestyle="--",
            label="Dev loss"
        )

    axes[0].set_ylabel("loss")
    axes[0].set_xlabel("iteration")
    axes[0].set_title("Loss Curve")
    axes[0].legend(loc='upper right')

    # plot accuracy curve
    axes[1].plot(
        train_score_x,
        runner.train_scores,
        color=train_color,
        label="Train accuracy"
    )

    if len(runner.dev_scores) > 0:
        axes[1].plot(
            dev_score_x,
            runner.dev_scores,
            color=dev_color,
            linestyle="--",
            label="Dev accuracy"
        )

    axes[1].set_ylabel("score")
    axes[1].set_xlabel("iteration")
    axes[1].set_title("Accuracy Curve")
    axes[1].legend(loc='lower right')

