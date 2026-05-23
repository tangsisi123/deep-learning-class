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
