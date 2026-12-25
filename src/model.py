import torch
from torch import nn

class CirrhosisPredictor(nn.Module):
    """
    A neural network model for predicting cirrhosis stages.

    This model uses a series of fully connected layers with ReLU activations
    and dropout for regularization. It returns logits; evaluation.predict_proba
    turns them into class probabilities.

    Args:
        input_dim (int): The number of input features.
        output_dim (int, optional): The number of output classes. Defaults to 3.
        softmax_output (bool, optional): True adds the softmax layer of the original code (see below).
            Defaults to False.
        dropout (float, optional): Dropout rate after the first two hidden layers. Defaults to 0.1, the value
            in the paper (the original code used 0.3).

    Attributes:
        fc (nn.Sequential): The sequence of fully connected layers that make up the model.
    """
    def __init__(self, input_dim, output_dim=3, softmax_output=False, dropout=0.1):
        super(CirrhosisPredictor, self).__init__()
        # Correction: the original code ended in a softmax layer. nn.CrossEntropyLoss applies log-softmax
        # itself, so the softmax was applied twice, which squashes the loss and slows learning.
        layers = [
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        ]
        if softmax_output:
            layers.append(nn.Softmax(dim=1))
        self.fc = nn.Sequential(*layers)

    def forward(self, x):
        """
        Defines the forward pass of the model.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output predictions after passing through the model.
        """
        return self.fc(x)