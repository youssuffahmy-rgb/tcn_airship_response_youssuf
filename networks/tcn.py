import torch
import torch.nn as nn
import math
import numpy as np

class TCN(nn.Module):
    """
    A Temporal Convolutional Neural Network (TCN) to process a time series of 7000 measurements.
    """

    def __init__(self, config):
        super().__init__()

        # Load config relevant to the network initialization
        self.config = config["network"]
        self.sequence_length = config["dataset_info"]["sequence_length"]

        # Parameters of convolutional layers
        self.conv_layers_parameters = (
            {"in_channels": self.config["obs_dim"], "out_channels": self.config["emb_dim"], "kernel_size":  1, "stride": 1, "padding": 0, "dilation": 1},
            {"in_channels": self.config["emb_dim"], "out_channels": self.config["emb_dim"], "kernel_size": 9, "stride": 1, "padding": 0, "dilation": 1},
            {"in_channels": self.config["emb_dim"], "out_channels": self.config["emb_dim"], "kernel_size": 9, "stride": 2, "padding": 0, "dilation": 1},
            {"in_channels": self.config["emb_dim"], "out_channels": self.config["emb_dim"], "kernel_size": 9, "stride": 4, "padding": 0, "dilation": 1},
            {"in_channels": self.config["emb_dim"], "out_channels": self.config["emb_dim"], "kernel_size": 9, "stride": 8, "padding": 0, "dilation": 1},
            # {"in_channels": self.config["emb_dim"], "out_channels": self.config["emb_dim"], "kernel_size": 3, "stride": 1, "padding": 0, "dilation": 1}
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

        # Define conv layers
        self.conv_layers = nn.ModuleList()
        seq_length_i = self.sequence_length
        for conv_layer_parameters in self.conv_layers_parameters:
            seq_length_i = self.calc_output_length(seq_length_i, *list(conv_layer_parameters.values())[2:])

            if self.config["normalization"] == "layer_norm":
                self.conv_layers.append(nn.Sequential(
                    nn.Conv1d(**conv_layer_parameters),
                    nn.LayerNorm([self.config["emb_dim"], seq_length_i],
                                 elementwise_affine=self.config["elementwise_affine_transformation"]),
                    self.activation_fn
                ))
            elif self.config["normalization"] == "batch_norm":
                self.conv_layers.append(nn.Sequential(
                    nn.Conv1d(**conv_layer_parameters),
                    nn.BatchNorm1d(self.config["emb_dim"], affine=self.config["elementwise_affine_transformation"]),
                    self.activation_fn
                ))
            else:
                self.conv_layers.append(nn.Sequential(
                    nn.Conv1d(**conv_layer_parameters),
                    self.activation_fn
                ))

        # Define output layer
        if self.config["normalization"]:
            if self.config["normalization"] == "layer_norm":
                self.output_layer = nn.Sequential(nn.Flatten(start_dim=1),
                                                  nn.Linear(seq_length_i * self.config["emb_dim"],
                                                            8 * self.config["emb_dim"]),
                                                  nn.LayerNorm(8 * self.config["emb_dim"],
                                                               elementwise_affine=self.config[
                                                                   "elementwise_affine_transformation"]),
                                                  self.activation_fn,
                                                  nn.Linear(8 * self.config["emb_dim"],
                                                            4 * self.config["emb_dim"]),
                                                  nn.LayerNorm(4 * self.config["emb_dim"],
                                                               elementwise_affine=self.config[
                                                                   "elementwise_affine_transformation"]),
                                                  self.activation_fn,
                                                  nn.Linear(4 * self.config["emb_dim"], self.config["out_dim"]))
            elif self.config["normalization"] == "batch_norm":
                self.output_layer = nn.Sequential(nn.Flatten(start_dim=1),
                                                  nn.Linear(seq_length_i * self.config["emb_dim"],
                                                            8 * self.config["emb_dim"]),
                                                  nn.BatchNorm1d(8 * self.config["emb_dim"],
                                                                 affine=self.config["elementwise_affine_transformation"]),
                                                  self.activation_fn,
                                                  nn.Linear(8 * self.config["emb_dim"],
                                                            4 * self.config["emb_dim"]),
                                                  nn.BatchNorm1d(4 * self.config["emb_dim"],
                                                                 affine=self.config["elementwise_affine_transformation"]),
                                                  self.activation_fn,
                                                  nn.Linear(4 * self.config["emb_dim"], self.config["out_dim"]))
            else:
                raise RuntimeError("Invalid normalization config.")
        else:
            self.output_layer = nn.Sequential(nn.Flatten(start_dim=1),
                                              nn.Linear(seq_length_i * self.config["emb_dim"],
                                                        8 * self.config["emb_dim"]),
                                              self.activation_fn,
                                              nn.Linear(8 * self.config["emb_dim"],
                                                        4 * self.config["emb_dim"]),
                                              self.activation_fn,
                                              nn.Linear(4 * self.config["emb_dim"], self.config["out_dim"]))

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

    @staticmethod
    def calc_output_length(input_length, kernel_size, stride=1, padding=0, dilation=1):
        output_length = math.floor((input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1)
        return output_length

    def get_output_length_after_conv_layers(self):
        output_length = self.sequence_length
        for conv_layer_parameter in self.conv_layers_parameters:
            output_length = self.calc_output_length(output_length, *list(conv_layer_parameter.values())[2:])
        return output_length

    def forward(self, x):

        for conv_layer in self.conv_layers:
            x = conv_layer(x)

        x = self.output_layer(x)
        return x
