import torch
import torch.nn as nn
import math


class TCN(nn.Module):
    """
    A Temporal Convolutional Neural Network (TCN) to process a time series of 7000 measurements.
    """

    _CONV_LAYERS_PARAMETERS = (
        {"kernel_size": 10, "stride": 1, "padding": 0, "dilation": 1},
        {"kernel_size": 10, "stride": 2, "padding": 0, "dilation": 1},
        {"kernel_size": 10, "stride": 5, "padding": 0, "dilation": 1},
        {"kernel_size": 10, "stride": 10, "padding": 0, "dilation": 1},
        {"kernel_size": 10, "stride": 1, "padding": 0, "dilation": 1}
    )
    _INPUT_SEQUENCE_LENGTH = 7000

    def __init__(self, config):
        super().__init__()

        # Load config relevant to the network initialization
        self.config = config["network"]

        # Set activation function
        if self.config["activation"] == "relu":
            self.activation_fn = nn.ReLU()
            self.nonlinearity_name_for_init = "relu"
        elif self.config["activation"] == "leaky_relu":
            self.activation_fn = nn.LeakyReLU()
            self.nonlinearity_name_for_init = "leaky_relu"
        else:
            raise RuntimeError(f"activation function must be 'relu' or 'leaky_relu', not {config['activation']}")

        # Define input layer
        if self.config["normalization"] == "layer_norm":
            self.input_layer = nn.Sequential(
                nn.Linear(self.config["obs_dim"], self.config["emb_dim"]),
                nn.LayerNorm([self._INPUT_SEQUENCE_LENGTH, self.config["emb_dim"]],
                             elementwise_affine=self.config["elementwise_affine_transformation"]),
                self.activation_fn,
                Transpose()
            )
        elif self.config["normalization"] == "batch_norm":
            self.input_layer = nn.Sequential(
                nn.Linear(self.config["obs_dim"], self.config["emb_dim"]),
                Transpose(),
                nn.BatchNorm1d(self.config["emb_dim"], affine=self.config["elementwise_affine_transformation"]),
                self.activation_fn
                )
        else:
            self.input_layer = nn.Sequential(
                nn.Linear(self.config["obs_dim"], self.config["emb_dim"]),
                self.activation_fn,
                Transpose()
            )

        # Define conv layers
        self.conv_layers = nn.ModuleList()
        seq_length_i = self._INPUT_SEQUENCE_LENGTH
        for conv_layer_parameter in self._CONV_LAYERS_PARAMETERS:
            seq_length_i = self.calc_output_length(seq_length_i,
                                                   conv_layer_parameter["kernel_size"],
                                                   stride=conv_layer_parameter["stride"],
                                                   padding=conv_layer_parameter["padding"],
                                                   dilation=conv_layer_parameter["dilation"])

            if self.config["normalization"] == "layer_norm":
                self.conv_layers.append(nn.Sequential(
                    nn.Conv1d(self.config["emb_dim"],
                              self.config["emb_dim"],
                              conv_layer_parameter["kernel_size"],
                              stride=conv_layer_parameter["stride"],
                              padding=conv_layer_parameter["padding"],
                              dilation=conv_layer_parameter["dilation"]),
                    nn.LayerNorm([self.config["emb_dim"], seq_length_i],
                                 elementwise_affine=self.config["elementwise_affine_transformation"]),
                    self.activation_fn
                ))
            elif self.config["normalization"] == "batch_norm":
                self.conv_layers.append(nn.Sequential(
                    nn.Conv1d(self.config["emb_dim"],
                              self.config["emb_dim"],
                              conv_layer_parameter["kernel_size"],
                              stride=conv_layer_parameter["stride"],
                              padding=conv_layer_parameter["padding"],
                              dilation=conv_layer_parameter["dilation"]),
                    nn.BatchNorm1d(self.config["emb_dim"], affine=self.config["elementwise_affine_transformation"]),
                    self.activation_fn
                ))
            else:
                self.conv_layers.append(nn.Sequential(
                    nn.Conv1d(self.config["emb_dim"],
                              self.config["emb_dim"],
                              conv_layer_parameter["kernel_size"],
                              stride=conv_layer_parameter["stride"],
                              padding=conv_layer_parameter["padding"],
                              dilation=conv_layer_parameter["dilation"]),
                    self.activation_fn
                ))

        # Define output layer
        if self.config["normalization"] and self.config["deeper"]:
            if self.config["normalization"] == "batch_norm":
                self.output_layer = nn.Sequential(nn.Flatten(start_dim=1),
                                                  nn.Linear(seq_length_i * self.config["emb_dim"],
                                                            seq_length_i * self.config["emb_dim"]),
                                                  nn.BatchNorm1d(seq_length_i * self.config["emb_dim"], affine=self.config["elementwise_affine_transformation"]),
                                                  self.activation_fn,
                                                  nn.Linear(seq_length_i * self.config["emb_dim"],
                                                            self.config["emb_dim"]),
                                                  nn.BatchNorm1d(self.config["emb_dim"], affine=self.config["elementwise_affine_transformation"]),
                                                  self.activation_fn,
                                                  nn.Linear(self.config["emb_dim"], self.config["out_dim"]))
            elif self.config["normalization" == "layer_norm"]:
                self.output_layer = nn.Sequential(nn.Flatten(start_dim=1),
                                                  nn.Linear(seq_length_i * self.config["emb_dim"],
                                                            seq_length_i * self.config["emb_dim"]),
                                                  nn.LayerNorm(seq_length_i * self.config["emb_dim"],
                                                               elementwise_affine=self.config[
                                                                   "elementwise_affine_transformation"]),
                                                  self.activation_fn,
                                                  nn.Linear(seq_length_i * self.config["emb_dim"],
                                                            self.config["emb_dim"]),
                                                  nn.LayerNorm(self.config["emb_dim"],
                                                               elementwise_affine=self.config[
                                                                   "elementwise_affine_transformation"]),
                                                  self.activation_fn,
                                                  nn.Linear(self.config["emb_dim"], self.config["out_dim"]))
        elif self.config["deeper"]:
            self.output_layer = nn.Sequential(nn.Flatten(start_dim=1),
                                              nn.Linear(seq_length_i * self.config["emb_dim"],
                                                        seq_length_i * self.config["emb_dim"]),
                                              self.activation_fn,
                                              nn.Linear(seq_length_i * self.config["emb_dim"],
                                                        self.config["emb_dim"]),
                                              self.activation_fn,
                                              nn.Linear(self.config["emb_dim"], self.config["out_dim"]))
        else:
            self.output_layer = nn.Sequential(nn.Flatten(start_dim=1),
                                              nn.Linear(seq_length_i * self.config["emb_dim"], self.config["out_dim"]))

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
        return math.floor((input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1)

    def get_output_length_after_conv_layers(self):
        output_length = self._INPUT_SEQUENCE_LENGTH
        for conv_layer_parameter in self._CONV_LAYERS_PARAMETERS:
            output_length = self.calc_output_length(output_length, *conv_layer_parameter.values())
        return output_length

    def forward(self, x):
        x = self.input_layer(x)

        for conv_layer in self.conv_layers:
            x = conv_layer(x)

        x = self.output_layer(x)

        return x


class Transpose(nn.Module):
    @staticmethod
    def forward(x):
        x = x.transpose(1, 2)
        return x
