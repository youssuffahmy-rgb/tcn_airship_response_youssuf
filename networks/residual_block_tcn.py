import torch
import torch.nn as nn
import math
import numpy as np
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Sequence, Tuple



class MonteCarloDropout(nn.Dropout):
    """

    Source https://unit8co.github.io/darts/_modules/darts/utils/torch.html

    Defines Monte Carlo dropout Module as defined
    in the paper https://arxiv.org/pdf/1506.02142.pdf.
    In summary, This technique uses the regular dropout
    which can be interpreted as a Bayesian approximation of
    a well-known probabilistic model: the Gaussian process.
    We can treat the many different networks
    (with different neurons dropped out) as Monte Carlo samples
    from the space of all available models. This provides mathematical
    grounds to reason about the model’s uncertainty and, as it turns out,
    often improves its performance.
    """

    # We need to init it to False as some models may start by
    # a validation round, in which case MC dropout is disabled.
    mc_dropout_enabled: bool = False

    def train(self, mode: bool = True):
        # NOTE: we could use the line below if self.mc_dropout_rate represented
        # a rate to be applied at inference time, and self.applied_rate the
        # actual rate to be used in self.forward(). However, the original paper
        # considers the same rate for training and inference; we also stick to this.

        # self.applied_rate = self.p if mode else self.mc_dropout_rate

        if mode:  # in train mode, keep dropout as is
            self.mc_dropout_enabled = True

        # in eval mode, bank on the mc_dropout_enabled flag
        # mc_dropout_enabled is set equal to "mc_dropout" param given to predict()

    def forward(self, input: Tensor) -> Tensor:
        # NOTE: we could use the following line in case a different rate
        # is used for inference:
        # return F.dropout(input, self.applied_rate, True, self.inplace)

        return F.dropout(input, self.p, self.mc_dropout_enabled, self.inplace)

class _ResidualBlock(nn.Module):
    """
    Source https://unit8co.github.io/darts/_modules/darts/models/forecasting/tcn_model.html#TCNModel
    """
    def __init__(
        self,
        num_filters: int,
        kernel_size: int,
        dilation_base: int,
        dropout_fn,
        weight_norm: bool,
        nr_blocks_below: int,
        num_layers: int,
        input_size: int,
        target_size: int,
        input_sequence_length: int
    ):
        """PyTorch module implementing a residual block module used in `_TCNModule`.

        Parameters
        ----------
        num_filters
            The number of filters in a convolutional layer of the TCN.
        kernel_size
            The size of every kernel in a convolutional layer.
        dilation_base
            The base of the exponent that will determine the dilation on every level.
        dropout_fn
            The dropout function to be applied to every convolutional layer.
        weight_norm
            Boolean value indicating whether to use weight normalization.
        nr_blocks_below
            The number of residual blocks before the current one.
        num_layers
            The number of convolutional layers.
        input_size
            The dimensionality of the input time series of the whole network.
        target_size
            The dimensionality of the output time series of the whole network.

        Inputs
        ------
        x of shape `(batch_size, in_dimension, input_chunk_length)`
            Tensor containing the features of the input sequence.
            in_dimension is equal to `input_size` if this is the first residual block,
            in all other cases it is equal to `num_filters`.

        Outputs
        -------
        y of shape `(batch_size, out_dimension, input_chunk_length)`
            Tensor containing the output sequence of the residual block.
            out_dimension is equal to `output_size` if this is the last residual block,
            in all other cases it is equal to `num_filters`.
        """
        super().__init__()

        self.dilation_base = dilation_base
        self.kernel_size = kernel_size
        self.dropout_fn = dropout_fn
        self.num_layers = num_layers
        self.nr_blocks_below = nr_blocks_below

        input_dim = input_size if nr_blocks_below == 0 else num_filters
        output_dim = target_size if nr_blocks_below == num_layers - 1 else num_filters
        self.conv1 = nn.Conv1d(input_dim,num_filters,kernel_size,dilation=(dilation_base**nr_blocks_below),)
        self.conv2 = nn.Conv1d(num_filters,output_dim,kernel_size,dilation=(dilation_base**nr_blocks_below),)
        
        self.layer_norm_1 = nn.LayerNorm(normalized_shape=input_sequence_length)
        self.layer_norm_2 = nn.LayerNorm(normalized_shape=input_sequence_length)
        # if weight_norm:
        #     self.conv1, self.conv2 = nn.utils.weight_norm(
        #         self.conv1
        #     ), nn.utils.weight_norm(self.conv2)

        if weight_norm:
            self.conv1, self.conv2 = nn.utils.parametrizations.weight_norm(
                self.conv1
            ), nn.utils.parametrizations.weight_norm(self.conv2)            

        if input_dim != output_dim:
            self.conv3 = nn.Conv1d(input_dim, output_dim, 1)

    def forward(self, x):
        residual = x

        # first step
        left_padding = (self.dilation_base**self.nr_blocks_below) * (
            self.kernel_size - 1
        )
        x = F.pad(x, (left_padding, 0))
        x = self.conv1(x)
        #Get size of x
        x = self.layer_norm_1(x)
        x = F.relu(x)
        x = self.dropout_fn(x)


        # second step
        x = F.pad(x, (left_padding, 0))
        x = self.conv2(x)
        x = self.layer_norm_2(x)

        if self.nr_blocks_below < self.num_layers - 1:
            x = F.relu(x)
        x = self.dropout_fn(x)

        # add residual
        if self.conv1.in_channels != self.conv2.out_channels:
            residual = self.conv3(residual)
        x = x + residual

        return x

class CausalTCN(nn.Module):
    """
    A Temporal Convolutional Neural Network (TCN) to process a time series of 7000 measurements.
    """

    def __init__(self, config):
        super().__init__()

        # Load config relevant to the network initialization
        self.config = config["network"]
        self.sequence_length = config["dataset_info"]["sequence_length"]

        # Parameters of convolutional layers
        self.dropout = MonteCarloDropout(p=self.config["dropout"])
        self.residual_block_params = (
            {"num_filters": self.config["emb_dim"], "kernel_size":  1, "dilation_base": 2,"dropout_function":self.dropout,"weight_norm":self.config["weight_norm"],"nr_blocks_below":0,"num_layers":4,"input_size":self.config["obs_dim"],"target_size":self.config["out_dim"],"input_sequence_length":self.config["sequence_length"]},
            {"num_filters": self.config["emb_dim"], "kernel_size":  9, "dilation_base": 2,"dropout_function":self.dropout,"weight_norm":self.config["weight_norm"],"nr_blocks_below":1,"num_layers":4,"input_size":self.config["obs_dim"],"target_size":self.config["out_dim"],"input_sequence_length":self.config["sequence_length"]},
            {"num_filters": self.config["emb_dim"], "kernel_size":  9, "dilation_base": 2,"dropout_function":self.dropout,"weight_norm":self.config["weight_norm"],"nr_blocks_below":2,"num_layers":4,"input_size":self.config["obs_dim"],"target_size":self.config["out_dim"],"input_sequence_length":self.config["sequence_length"]},
            {"num_filters": self.config["emb_dim"], "kernel_size":  9, "dilation_base": 2,"dropout_function":self.dropout,"weight_norm":self.config["weight_norm"],"nr_blocks_below":3,"num_layers":4,"input_size":self.config["obs_dim"],"target_size":self.config["out_dim"],"input_sequence_length":self.config["sequence_length"]},
                )

               # Set activation function
        if self.config["activation"] == "relu":
            self.activation_fn = nn.ReLU()
            self.nonlinearity_name_for_init = "relu"
        elif self.config["activation"] == "leaky_relu":
            self.activation_fn = nn.LeakyReLU()
            self.nonlinearity_name_for_init = "leaky_relu"
        else:
            raise RuntimeError(f"activation function must be 'relu' or 'leaky_relu', not {config['activation']}")

        # Define residual block layers
        self.rb_layers = nn.ModuleList()
        for rb_layer_param in self.residual_block_params:
            params = list(rb_layer_param.values())
            self.rb_layers.append(
                _ResidualBlock(*params)
                )


        # Initialize weights
        if self.config["init_weights_normal"]:
            self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            torch.nn.init.kaiming_normal_(module.weight,
                                          a=0.01,
                                          mode="fan_in",
                                          nonlinearity=self.nonlinearity_name_for_init)
            module.bias.data.zero_()

    # @staticmethod
    def forward(self, x):
        for rb_layer in self.rb_layers:
            x = rb_layer(x)
        return x
