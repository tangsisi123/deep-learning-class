from abc import abstractmethod
import numpy as np

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass


class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        limit = np.sqrt(6.0 / (in_dim + out_dim))
        self.W = np.random.uniform(-limit, limit, size=(in_dim, out_dim))
        self.b = np.zeros((1, out_dim))

        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        self.input = X
        output = np.matmul(X, self.params['W']) + self.params['b']
        return output

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        W = self.params['W']
        # dL/dW = X^T @ grad
        self.grads['W'] = np.matmul(self.input.T, grad)

        # dL/db = sum over batch
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)

        # weight decay, equivalent to L2 regularization on W
        if self.weight_decay:
            self.grads['W'] += self.weight_decay_lambda * self.W

        # dL/dX = grad @ W^T
        grad_input = np.matmul(grad, self.W.T)

        return grad_input
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # Xavier-like initialization for convolution kernels
        fan_in = in_channels * kernel_size * kernel_size
        fan_out = out_channels * kernel_size * kernel_size
        limit = np.sqrt(6.0 / (fan_in + fan_out))

        # W shape: [out_channels, in_channels, kernel_size, kernel_size]
        self.W = np.random.uniform(
            -limit,
            limit,
            size=(out_channels, in_channels, kernel_size, kernel_size)
        )

        # b shape: [1, out_channels, 1, 1]
        # This shape makes broadcasting convenient.
        self.b = np.zeros((1, out_channels, 1, 1))

        self.params = {
            'W': self.W,
            'b': self.b
        }

        self.grads = {
            'W': None,
            'b': None
        }

        self.input = None
        self.input_padded = None

        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda
        
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)
    
    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        W : [1, out, in, k, k]
        no padding
        """
        self.input = X

        batch_size, in_channels, H, W = X.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        assert in_channels == self.in_channels

        # padding
        if padding > 0:
            X_padded = np.pad(
                X,
                pad_width=((0, 0), (0, 0), (padding, padding), (padding, padding)),
                mode='constant',
                constant_values=0
            )
        else:
            X_padded = X

        self.input_padded = X_padded

        _, _, H_padded, W_padded = X_padded.shape

        new_H = (H_padded - kernel_size) // stride + 1
        new_W = (W_padded - kernel_size) // stride + 1

        output = np.zeros((batch_size, out_channels, new_H, new_W))

        W_param = self.params['W']
        b_param = self.params['b']

        for n in range(batch_size):
            for oc in range(out_channels):
                for i in range(new_H):
                    for j in range(new_W):
                        h_start = i * stride
                        h_end = h_start + kernel_size
                        w_start = j * stride
                        w_end = w_start + kernel_size

                        region = X_padded[n, :, h_start:h_end, w_start:w_end]

                        output[n, oc, i, j] = (
                            np.sum(region * W_param[oc]) + b_param[0, oc, 0, 0]
                        )

        return output

    def backward(self, grads):
        """
        grads : [batch_size, out_channel, new_H, new_W]
        """
        X_padded = self.input_padded
        W_param = self.params['W']

        batch_size, in_channels, H_padded, W_padded = X_padded.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        _, _, new_H, new_W = grads.shape

        grad_X_padded = np.zeros_like(X_padded)
        grad_W = np.zeros_like(W_param)
        grad_b = np.zeros_like(self.params['b'])

        for n in range(batch_size):
            for oc in range(out_channels):
                for i in range(new_H):
                    for j in range(new_W):
                        h_start = i * stride
                        h_end = h_start + kernel_size
                        w_start = j * stride
                        w_end = w_start + kernel_size

                        region = X_padded[n, :, h_start:h_end, w_start:w_end]
                        grad_value = grads[n, oc, i, j]

                        # dL/dW
                        grad_W[oc] += grad_value * region

                        # dL/db
                        grad_b[0, oc, 0, 0] += grad_value

                        # dL/dX
                        grad_X_padded[n, :, h_start:h_end, w_start:w_end] += (
                            grad_value * W_param[oc]
                        )

        self.grads['W'] = grad_W
        self.grads['b'] = grad_b

        # remove padding from grad_X
        if padding > 0:
            grad_X = grad_X_padded[:, :, padding:-padding, padding:-padding]
        else:
            grad_X = grad_X_padded

        return grad_X
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}
        
class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None

        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output

class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes

        self.has_softmax = True

        self.predicts = None
        self.labels = None
        self.label_indices = None
        self.probs = None
        self.grads = None

        self.optimizable = False

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        # / ---- your codes here ----/
        self.predicts = predicts

        # labels may be class indices or one-hot vectors
        if labels.ndim == 2:
            label_indices = np.argmax(labels, axis=1)
        else:
            label_indices = labels.astype(int)

        self.labels = labels
        self.label_indices = label_indices

        batch_size = predicts.shape[0]

        if self.has_softmax:
            probs = softmax(predicts)
        else:
            probs = predicts

        # avoid log(0)
        probs = np.clip(probs, 1e-12, 1.0)
        self.probs = probs

        correct_probs = probs[np.arange(batch_size), label_indices]
        loss = -np.mean(np.log(correct_probs))

        return loss
    
    def backward(self):
        # first compute the grads from the loss to the input
        # / ---- your codes here ----/
        # Then send the grads to model for back propagation
        batch_size = self.predicts.shape[0]

        if self.has_softmax:
            # For softmax + cross entropy:
            # dL/dlogits = probs - one_hot(labels)
            grads = self.probs.copy()
            grads[np.arange(batch_size), self.label_indices] -= 1
            grads /= batch_size
        else:
            # If softmax is cancelled, predicts are treated as probabilities.
            # dL/dp = -1 / p for the correct class.
            grads = np.zeros_like(self.probs)
            grads[np.arange(batch_size), self.label_indices] = (
                -1.0 / self.probs[np.arange(batch_size), self.label_indices]
            )
            grads /= batch_size

        self.grads = grads

        # Then send the grads to model for back propagation
        if self.model is not None:
            self.model.backward(self.grads)

        return self.grads

    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition