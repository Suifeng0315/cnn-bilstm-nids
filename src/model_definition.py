import torch  # PyTorch
import torch.nn as nn  # neural-network modules
import torch.nn.functional as F  # functional interface

class NIDSModel(nn.Module):  # CNN-BiLSTM intrusion-detection model
    def __init__(self, input_channels, input_length, num_classes):  # model initialisation
        super(NIDSModel, self).__init__()  # initialise the parent class
        
        # 1D-CNN Layers
        # Input shape: (batch, 1, input_length)
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=1)  # first 1D convolution layer
        self.bn1 = nn.BatchNorm1d(64)  # first batch-normalisation layer
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)  # second 1D convolution layer
        self.bn2 = nn.BatchNorm1d(128)  # second batch-normalisation layer

        self.pool = nn.MaxPool1d(kernel_size=2)  # max pooling to shorten the sequence
        
        # BiLSTM Layers
        # Input to LSTM needs to be (batch, seq_len, features)
        # After pooling, length is input_length // 2
        
        self.lstm1 = nn.LSTM(input_size=128, hidden_size=64, batch_first=True, bidirectional=True)  # single-layer bidirectional LSTM
        
        # Fully Connected Layers
        
        self.fc1 = nn.Linear(128, 128)  # first fully connected layer
        self.dropout3 = nn.Dropout(0.3)  # dropout after the first fully connected layer
        self.fc2 = nn.Linear(128, num_classes)  # output layer

    def forward(self, x):  # forward pass
        # x: (batch, input_length) -> (batch, 1, input_length)
        if x.dim() == 2:  # if the input is 2-D
            x = x.unsqueeze(1)  # add a channel dimension
            
        # CNN
        x = self.conv1(x)  # convolution to extract local features
        x = self.bn1(x)  # batch normalisation of the convolution output
        x = F.relu(x)  # ReLU activation
        x = self.conv2(x)  # second convolution
        x = self.bn2(x)  # batch normalisation of the second convolution output
        x = F.relu(x)  # ReLU activation


        x = self.pool(x)  # max pooling of the convolution output
        
        # Prepare for LSTM: (batch, channels, seq_len) -> (batch, seq_len, channels)
        x = x.permute(0, 2, 1)  # reorder dimensions for the LSTM input
        
        # BiLSTM
        _, (h_n, _) = self.lstm1(x)  # final hidden states of the bidirectional LSTM
        
        # concatenate the last forward and backward hidden states to obtain the sequence representation
        x = torch.cat((h_n[-2], h_n[-1]), dim=1)
        #x = self.dropout2(x)
        # FC
        x = F.relu(self.fc1(x))  # first fully connected layer with ReLU
        x = self.dropout3(x)  # dropout on the first fully connected layer
        
        outputs = self.fc2(x)  # output logits
        
        return outputs  # return the model output

def build_model(input_shape, num_classes):  # helper that builds the model
    # input_shape is (features, 1) or similar from Keras logic
    # We extract input_length from it
    input_length = input_shape[0]  # sequence length from the input shape
    return NIDSModel(input_channels=1, input_length=input_length, num_classes=num_classes)  # return the model instance
