from .op import *
import pickle

class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None):
        self.size_list = size_list
        self.act_func = act_func

        if size_list is not None and act_func is not None:
            self.layers = []
            for i in range(len(size_list) - 1):
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                if act_func == 'Logistic':
                    raise NotImplementedError
                elif act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(size_list) - 2:
                    self.layers.append(layer_f)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]

        for i in range(len(self.size_list) - 1):
            self.layers = []
            for i in range(len(self.size_list) - 1):
                layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
                layer.W = param_list[i + 2]['W']
                layer.b = param_list[i + 2]['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                layer.weight_decay = param_list[i + 2]['weight_decay']
                layer.weight_decay_lambda = param_list[i+2]['lambda']
                if self.act_func == 'Logistic':
                    raise NotImplemented
                elif self.act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(self.size_list) - 2:
                    self.layers.append(layer_f)
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)
        

class Model_CNN(Layer):
    """
    A simple CNN model for MNIST classification.

    Structure:
        Input:  [batch_size, 1, 28, 28]
        Conv2D: 1 -> 8, kernel_size=3, stride=2, padding=1
        ReLU
        Flatten
        Linear: 8 * 14 * 14 -> 10
    """
    def __init__(
        self,
        in_channels=1,
        out_channels=4,
        kernel_size=3,
        stride=4,
        padding=1,
        input_size=28,
        num_classes=10
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.input_size = input_size
        self.num_classes = num_classes

        # Calculate output height/width after convolution
        conv_out_size = (input_size + 2 * padding - kernel_size) // stride + 1
        self.conv_out_size = conv_out_size

        # Layers
        self.conv1 = conv2D(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )

        self.relu1 = ReLU()

        self.fc = Linear(
            in_dim=out_channels * conv_out_size * conv_out_size,
            out_dim=num_classes
        )

        # Important: optimizer will update layers in self.layers
        self.layers = [
            self.conv1,
            self.relu1,
            self.fc
        ]

        # Save feature shape for backward reshape
        self.feature_shape = None

        # The model itself is not directly optimized
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        """
        X can be:
            [batch_size, 784]
            [batch_size, 28, 28]
            [batch_size, 1, 28, 28]

        Output:
            [batch_size, 10]
        """

        # If input is flattened, reshape it into image format
        if X.ndim == 2:
            X = X.reshape(X.shape[0], 1, self.input_size, self.input_size)

        # If input is [batch_size, H, W], add channel dimension
        elif X.ndim == 3:
            X = X.reshape(X.shape[0], 1, X.shape[1], X.shape[2])

        # Now X should be [batch_size, 1, 28, 28]
        out = self.conv1(X)
        out = self.relu1(out)

        # Save shape before flattening for backward
        self.feature_shape = out.shape

        # Flatten: [batch_size, out_channels, H, W] -> [batch_size, out_channels * H * W]
        out = out.reshape(out.shape[0], -1)

        # Fully connected layer
        out = self.fc(out)

        return out

    def backward(self, loss_grad):
        """
        loss_grad: [batch_size, 10]
        """

        # Backward through Linear
        grads = self.fc.backward(loss_grad)

        # Reshape back to convolution feature map shape
        grads = grads.reshape(self.feature_shape)

        # Backward through ReLU
        grads = self.relu1.backward(grads)

        # Backward through Conv2D
        grads = self.conv1.backward(grads)

        return grads
    
    def save_model(self, save_path):
        param_dict = {
            'model_type': 'CNN',
            'in_channels': self.in_channels,
            'out_channels': self.out_channels,
            'kernel_size': self.kernel_size,
            'stride': self.stride,
            'padding': self.padding,
            'input_size': self.input_size,
            'num_classes': self.num_classes,

            'conv1': {
                'W': self.conv1.params['W'],
                'b': self.conv1.params['b'],
                'weight_decay': self.conv1.weight_decay,
                'lambda': self.conv1.weight_decay_lambda
            },

            'fc': {
                'W': self.fc.params['W'],
                'b': self.fc.params['b'],
                'weight_decay': self.fc.weight_decay,
                'lambda': self.fc.weight_decay_lambda
            }
        }

        with open(save_path, 'wb') as f:
            pickle.dump(param_dict, f)

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_dict = pickle.load(f)

        self.__init__(
            in_channels=param_dict['in_channels'],
            out_channels=param_dict['out_channels'],
            kernel_size=param_dict['kernel_size'],
            stride=param_dict['stride'],
            padding=param_dict['padding'],
            input_size=param_dict['input_size'],
            num_classes=param_dict['num_classes']
        )

        self.conv1.W = param_dict['conv1']['W']
        self.conv1.b = param_dict['conv1']['b']
        self.conv1.params['W'] = self.conv1.W
        self.conv1.params['b'] = self.conv1.b
        self.conv1.weight_decay = param_dict['conv1']['weight_decay']
        self.conv1.weight_decay_lambda = param_dict['conv1']['lambda']

        self.fc.W = param_dict['fc']['W']
        self.fc.b = param_dict['fc']['b']
        self.fc.params['W'] = self.fc.W
        self.fc.params['b'] = self.fc.b
        self.fc.weight_decay = param_dict['fc']['weight_decay']
        self.fc.weight_decay_lambda = param_dict['fc']['lambda']
