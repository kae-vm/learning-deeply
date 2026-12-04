#!/usr/bin/env python
# coding: utf-8

# # Introduction to Deep Learning, Assignment 2, Task 2
# 
# # Introduction
# 
# The goal of this assignment is to learn how to use encoder-decoder recurrent neural networks (RNNs) in **PyTorch**. Specifically we will be dealing with a sequence-to-sequence problem and try to build recurrent models that can learn the principles behind simple arithmetic operations (**integer addition and subtraction**).
# 
# <img src="https://i.ibb.co/5Ky5pbk/Screenshot-2023-11-10-at-07-51-21.png" alt="Screenshot-2023-11-10-at-07-51-21" border="0" width="500">
# 
# When using the Lab Computers, download the Jupyter Notebook to one of the machines first.
# 
# If you want to use Google Colab, you should first copy this notebook and enable GPU runtime in 'Runtime -> Change runtime type -> Hardware acceleration -> GPU'.
# 

# # Function definitions for creating the datasets
# 
# First we need to create our datasets that are going to be used for training our models.
# 
# In order to create image queries of simple arithmetic operations such as '15+13' or '42-10' we need to create images of '+' and '-' signs using the ***opencv*** library. We will use these operand signs together with the MNIST dataset to represent the digits.
# 

import random
import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.ndimage import rotate
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import torchvision

# Set device (use GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# Create plus/minus operand signs
def generate_images(number_of_images=50, sign='-'):
    blank_images = np.zeros([number_of_images, 28, 28])  # Dimensionality matches the size of MNIST images (28x28)
    x = np.random.randint(12, 16, (number_of_images, 2)) # Randomized x coordinates
    y1 = np.random.randint(6, 10, number_of_images)       # Randomized y coordinates
    y2 = np.random.randint(18, 22, number_of_images)      # Randomized y coordinates

    for i in range(number_of_images): # Generate line coordinates
        cv2.line(blank_images[i], (y1[i], x[i,0]), (y2[i], x[i, 1]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '+':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '*':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
            blank_images[i] = rotate(blank_images[i], -50, reshape=False)
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '/':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
            blank_images[i] = rotate(blank_images[i], -50, reshape=False)

    return blank_images


def to_padded_chars(integer, max_len=3, pad_right=False):
    """
    Returns a string of len()=max_len, containing the integer padded with ' ' on either right or left side
    """
    length = len(str(integer))
    padding = (max_len - length) * ' '
    if pad_right:
        return str(integer) + padding
    else:
        return padding + str(integer)

def create_data(highest_integer, num_addends=2, operands=['+', '-']):
    """
    Creates the following data for all pairs of integers up to [1:highest integer][+/-][1:highest_integer]:

    @return:
    X_text: '51+21' -> text query of an arithmetic operation (5)
    X_img : Stack of MNIST images corresponding to the query (5 x 28 x 28) -> sequence of 5 images of size 28x28
    y_text: '72 ' -> answer of the arithmetic text query
    y_img : Stack of MNIST images corresponding to the answer (3 x 28 x 28) -> sequence of 3 images of size 28x28
    """
    num_indices = [np.where(MNIST_labels == i)[0] for i in range(10)]
    num_data = [MNIST_data[inds] for inds in num_indices]
    image_mapping = dict(zip(unique_characters[:10], num_data))
    image_mapping['-'] = generate_images()
    image_mapping['+'] = generate_images(sign='+')
    image_mapping['*'] = generate_images(sign='*')
    image_mapping[' '] = np.zeros([1, 28, 28])

    X_text = []
    X_img = []
    y_text = []
    y_img = []

    for i in range(highest_integer + 1):      # First addend
        for j in range(highest_integer + 1):  # Second addend
            for sign in operands: # Create all possible combinations of operands
                query_string = to_padded_chars(str(i) + sign + str(j), max_len=max_query_length, pad_right=True)
                query_image = []
                for n, char in enumerate(query_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    query_image.append(image_set[index].squeeze())

                result = eval(query_string)
                result_string = to_padded_chars(result, max_len=max_answer_length, pad_right=True)
                result_image = []
                for n, char in enumerate(result_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    result_image.append(image_set[index].squeeze())

                X_text.append(query_string)
                X_img.append(np.stack(query_image))
                y_text.append(result_string)
                y_img.append(np.stack(result_image))

    return np.stack(X_text), np.stack(X_img)/255., np.stack(y_text), np.stack(y_img)/255.


# # Creating our data
# 
# The dataset consists of 20000 samples (additions and subtractions between all 2-digit integers) and they have two kinds of inputs and label modalities:
# 
#   **X_text**: strings containing queries of length 5: ['  1+1  ', '11-18', ...]
# 
#   **X_image**: a stack of images representing a single query, dimensions: [5, 28, 28]
# 
#   **y_text**: strings containing answers of length 3: ['  2', '156']
# 
#   **y_image**: a stack of images that represents the answer to a query, dimensions: [3, 28, 28]
# 

# Illustrate the generated query/answer pairs

unique_characters = '0123456789+- '       # All unique characters used in the queries (13 in total: digits 0-9, operands +, -, and space ' ')
highest_integer = 99                      # Highest value of integers contained in the queries

max_int_length = len(str(highest_integer))# Maximum number of characters in an integer
max_query_length = max_int_length * 2 + 1 # Maximum length of the query string (e.g. '22+10')
max_answer_length = 3                     # Maximum length of the answer string (e.g. '-98')

# Load MNIST dataset via torchvision
mnist_train = torchvision.datasets.MNIST(root='./data', train=True, download=True)
MNIST_data = mnist_train.data.numpy()
MNIST_labels = mnist_train.targets.numpy()

# Create the data
X_text, X_img, y_text, y_img = create_data(highest_integer)
print("Data shapes:")
print(f"X_text: {X_text.shape}, X_img: {X_img.shape}, y_text: {y_text.shape}, y_img: {y_img.shape}")

## Display sample query/answer pairs
def display_sample(n):
    labels = ['X_img:', 'y_img:']
    for i, data in enumerate([X_img, y_img]):
        plt.subplot(1, 2, i + 1)
        plt.axis('off')
        plt.title(labels[i])
        plt.imshow(np.hstack(data[n]), cmap='gray')
    print('='*50, f'\nQuery #{n}\n\nX_text: "{X_text[n]}" = y_text: "{y_text[n]}"')
    plt.show()

for _ in range(3):
    display_sample(np.random.randint(0, len(X_text)))


# ## Helper functions
# 
# The functions below will help with input/output of the data (one-hot encoding and decoding).
# 

# One-hot encoding/decoding the text queries/answers so that they can be processed using RNNs

def encode_labels(labels, max_len=3):
    n = len(labels)
    length = len(labels[0])
    char_map = dict(zip(unique_characters, range(len(unique_characters))))
    one_hot = np.zeros([n, length, len(unique_characters)], dtype=np.float32)
    for i, label in enumerate(labels):
        for j, char in enumerate(label):
            one_hot[i, j, char_map[char]] = 1.0
    return torch.tensor(one_hot, dtype=torch.float32)

def decode_labels(logits_or_onehot):
    if isinstance(logits_or_onehot, torch.Tensor):
        pred = torch.argmax(logits_or_onehot, dim=2).cpu().numpy()
    else:
        pred = np.argmax(logits_or_onehot, axis=2)
    predicted = [''.join([unique_characters[i] for i in seq]) for seq in pred]
    return predicted

X_text_onehot = encode_labels(X_text)
y_text_onehot = encode_labels(y_text)

print(f"X_text_onehot shape: {X_text_onehot.shape}, y_text_onehot shape: {y_text_onehot.shape}")


# ---
# ---
# 
# ## I. Text-to-Text RNN Model
# 
# The following code showcases how Recurrent Neural Networks (RNNs) are built using **PyTorch**. The architecture consists of:
# 
# 1. **Encoder LSTM:** Encodes the input sequence into a context vector (last hidden state).
# 2. **Decoder Context Repeat:** Repeats the context vector across the $T=3$ output time steps.
# 3. **Decoder LSTM:** Processes the repeated sequence into hidden states at each output time step.
# 4. **Linear Output Layer:** Projects the hidden state at each time step to class logits over the 13 unique characters.
# 
# <img src="https://i.ibb.co/NY7FFTc/Screenshot-2023-11-10-at-09-27-25.png" alt="Screenshot-2023-11-10-at-09-27-25" border="0" width="500">

class Text2TextRNN(nn.Module):
    """
    Sequence-to-sequence RNN model for arithmetic queries in PyTorch
    """
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256, max_target_len=max_answer_length):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_target_len = max_target_len

        # Encoder: reads query sequence of length 5
        self.encoder = nn.LSTM(input_size=vocab_size, hidden_size=hidden_size, batch_first=True)

        # Decoder: receives context vector repeated for 3 output steps
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)

        # Output projection to character vocabulary logits
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        # x: (Batch, seq_len=5, vocab_size=13)
        _, (h_n, _) = self.encoder(x) # h_n: (1, Batch, hidden_size)

        # Format context vector as (Batch, 1, hidden_size) and repeat 3 times
        context = h_n.permute(1, 0, 2)
        decoder_input = context.repeat(1, self.max_target_len, 1) # (Batch, 3, hidden_size)

        # Decode
        decoder_out, _ = self.decoder(decoder_input) # (Batch, 3, hidden_size)
        logits = self.fc(decoder_out)                # (Batch, 3, vocab_size)
        return logits


# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X_text_onehot, y_text_onehot, test_size=0.2, random_state=42
)

# Convert one-hot target tensors to integer class indices for CrossEntropyLoss: (N, 3)
y_train_indices = torch.argmax(y_train, dim=2)
y_test_indices = torch.argmax(y_test, dim=2)

train_dataset = TensorDataset(X_train, y_train_indices)
test_dataset = TensorDataset(X_test, y_test_indices)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# Instantiate model, optimizer, and loss criterion
model = Text2TextRNN().to(device)
optimizer = optim.Adam(model.parameters(), lr=3e-3)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
criterion = nn.CrossEntropyLoss()

# Training loop
epochs = 30
for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizer.zero_grad()
        logits = model(batch_x) # (Batch, 3, 13)
        # Flatten batch and sequence dimensions for cross entropy
        loss = criterion(logits.view(-1, len(unique_characters)), batch_y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch_x)

    scheduler.step(total_loss / len(train_dataset))

    # Evaluate sequence accuracy on test set
    model.eval()
    correct_sequences = 0
    total_sequences = 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            logits = model(batch_x)
            preds = torch.argmax(logits, dim=2) # (Batch, 3)
            correct_sequences += (preds == batch_y).all(dim=1).sum().item()
            total_sequences += len(batch_x)

    seq_acc = correct_sequences / total_sequences
    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {total_loss/len(train_dataset):.4f} - Test Seq Accuracy: {seq_acc*100:.2f}%")

# Inspect predictions on sample queries
model.eval()
with torch.no_grad():
    sample_inputs = X_test[:10].to(device)
    sample_logits = model(sample_inputs)
    decoded_inputs = decode_labels(sample_inputs)
    decoded_preds = decode_labels(sample_logits)
    decoded_trues = decode_labels(y_test[:10])

    print("\nSample Predictions:")
    for query, pred, true in zip(decoded_inputs, decoded_preds, decoded_trues):
        status = "✓" if pred == true else "✗"
        print(f"Query: '{query}' | Predicted: '{pred}' | True: '{true}' [{status}]")


# ---
# ---
# 
# ## II. Generalization vs. Memorization
# Train the text-to-text model under different train/test split ratios (50%/50%, 25%/75%, 10%/90%). Evaluate character-level and sequence-level
# accuracy on unseen queries. Analyze and visualize common failure modes.

def run_experiment(test_size):
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_text_onehot, 
        y_text_onehot, 
        test_size=test_size, 
        random_state=42
    )

    # Convert one-hot target tensors to integer class indices for CrossEntropyLoss: (N, 3)
    y_train_indices = torch.argmax(y_train, dim=2)
    y_test_indices = torch.argmax(y_test, dim=2)

    train_dataset = TensorDataset(X_train, y_train_indices)
    test_dataset = TensorDataset(X_test, y_test_indices)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    # Instantiate model, optimizer, and loss criterion
    model = Text2TextRNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=3e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    epochs = 30
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x) # (Batch, 3, 13)
            # Flatten batch and sequence dimensions for cross entropy
            loss = criterion(logits.view(-1, len(unique_characters)), batch_y.view(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        scheduler.step(total_loss / len(train_dataset))

        # Evaluate sequence accuracy on test set
        model.eval()
        correct_sequences = 0
        total_sequences = 0
        correct_chars = 0
        total_chars = 0
        digit_errors = [0, 0, 0]

        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)

                logits = model(batch_x)
                preds = torch.argmax(logits, dim=2) # (Batch, 3)

                correct_sequences += (preds == batch_y).all(dim=1).sum().item()
                total_sequences += len(batch_x)

                correct_chars += (preds == batch_y).sum().item()
                total_chars += batch_y.numel()

                for i in range(3):
                    digit_errors[i] += (preds[:, i] != batch_y[:, i]).sum().item()

        char_acc = correct_chars / total_chars
        seq_acc = correct_sequences / total_sequences

        print(f"Epoch {epoch+1}/{epochs} - "
            f"Train Loss: {total_loss/len(train_dataset):.4f} - "
            f"Test Char Accuracy: {char_acc*100:.2f}% - "
            f"Test Seq Accuracy: {seq_acc*100:.2f}%")

        # Visualize the mistakes
        if epoch == epochs - 1:
            plt.figure(figsize=(6,4))
            plt.bar(
                ["Hundreds", "Tens", "Units"],
                digit_errors)

            plt.ylabel("Number of errors")
            plt.title(f"Failure Modes\n"
                      f"Train/Test = {round((1-test_size)*100)}/{int(test_size*100)}")
            plt.tight_layout()
            plt.savefig(f"texwork/pics/failure_modes_{round((1-test_size)*100)}_{int(test_size*100)}.png", dpi=300, bbox_inches="tight")
            plt.show()

    # Inspect predictions on sample queries
    model.eval()
    with torch.no_grad():
        sample_inputs = X_test[:10].to(device)
        sample_logits = model(sample_inputs)
        decoded_inputs = decode_labels(sample_inputs)
        decoded_preds = decode_labels(sample_logits)
        decoded_trues = decode_labels(y_test[:10])

        print("\nSample Predictions:")
        for query, pred, true in zip(decoded_inputs, decoded_preds, decoded_trues):
            status = "✓" if pred == true else "✗"
            print(f"Query: '{query}' | Predicted: '{pred}' | True: '{true}' [{status}]")


print("Training under 50%/50% train/test split ratio")
run_experiment(0.50)


print("Training under 25/75 train/test split ratio")
run_experiment(0.75)


print("Training under 10/90 train/test split ratio")
run_experiment(0.90)


# ---
# ---
# 
# ## III. Image-to-Text RNN Model
# 
# In this task, your model receives a sequence of MNIST images ($5 \times 28 \times 28$) representing the arithmetic query and predicts the result as a text string (length 3).
# 
# **Hints:**
# - Construct an encoder that processes each image in the sequence using a CNN feature extractor (or linear layer) followed by an `nn.LSTM`.
# - The decoder can follow the same architecture as the Text-to-Text model to produce character logits.
# 

## Your code: Implement and evaluate the Image-to-Text RNN model
class Image2TextRNN(nn.Module):
    """
    Image-to-sequence RNN model for arithmetic queries in PyTorch
    """
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256, max_target_len=max_answer_length):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_target_len = max_target_len

        # CNN applied independently to each 28x28 image
        self.cnn = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),  # 28 -> 14

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),  # 14 -> 7

        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(2),  # 7 -> 3

        nn.Flatten(),
    )

        self.cnn_output_size = 128 * 3 * 3
        self.image_to_feature = nn.Linear(self.cnn_output_size, hidden_size)

        # Encoder LSTM: processes the sequence of 5 image embeddings
        self.encoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)

        # Decoder: receives context vector repeated for 3 output steps
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)

        # Output projection to character vocabulary logits
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        batch_size, num_images, channels, height, width = x.shape
        x = x.reshape(batch_size * num_images, channels, height, width)
        image_embeddings = self.image_to_feature(self.cnn(x))
        image_embeddings = image_embeddings.reshape(batch_size, num_images, self.hidden_size)

        _, (h_n, c_n) = self.encoder(image_embeddings)

        # Repeat the context vector for each output position: (B, 3, hidden)
        dec_in = h_n.transpose(0, 1).repeat(1, self.max_target_len, 1)
        dec_out, _ = self.decoder(dec_in, (h_n, c_n))   # one parallel LSTM pass
        return self.fc(dec_out)                          # (B, 3, vocab)

        # Inference: greedy decoding, feed back own predictions
        dec_in = torch.zeros(batch_size, 1, self.vocab_size, device=x.device)  # <START>
        h, c = h_n, c_n
        outputs = []
        for _ in range(self.max_target_len):
            out, (h, c) = self.decoder(dec_in, (h, c))
            step_logits = self.fc(out.squeeze(1))                       # (B, vocab)
            outputs.append(step_logits)
            dec_in = torch.nn.functional.one_hot(
                step_logits.argmax(1, keepdim=True), self.vocab_size).float()
        return torch.stack(outputs, dim=1)                              # (B, 3, vocab)


X_images = torch.tensor(X_img, dtype=torch.float32)

# Add channel dimension: (N, 5, 1, 28, 28)
X_images = X_images.unsqueeze(2)

X_img_train, X_img_test, X_text_train, X_text_test, y_train, y_test = train_test_split(
    X_images,
    X_text_onehot,
    y_text_onehot,
    test_size=0.2,
    random_state=42
)

y_train_indices = torch.argmax(y_train, dim=2).long()
y_test_indices = torch.argmax(y_test, dim=2).long()

train_dataset = TensorDataset(X_img_train, y_train_indices)
test_dataset = TensorDataset(X_img_test, y_test_indices)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

model = Image2TextRNN(vocab_size=len(unique_characters), hidden_size=256).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

def evaluate_sequence_accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            preds = model(batch_x).argmax(dim=2)          # (B, 3)
            correct += (preds == batch_y).all(dim=1).sum().item()
            total += len(batch_x)
    return correct / total

epochs = 40
for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizer.zero_grad()
        logits = model(batch_x)                            # (B, 3, vocab)
        loss = criterion(logits.reshape(-1, len(unique_characters)),
                         batch_y.reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch_x)

    seq_acc = evaluate_sequence_accuracy(model, test_loader)
    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {total_loss/len(train_dataset):.4f} - Test Seq Accuracy: {seq_acc*100:.2f}%")

# Inspect predictions on sample queries
model.eval()
with torch.no_grad():
    sample_images = X_img_test[:10].to(device)
    sample_logits = model(sample_images)

    decoded_queries = decode_labels(X_text_test[:10])
    decoded_preds = decode_labels(sample_logits)
    decoded_trues = decode_labels(y_test[:10])

    print("\nSample Predictions:")
    for i, (quer, pred, true) in enumerate(zip(decoded_queries, decoded_preds, decoded_trues)):
        status = "✓" if pred == true else "✗"
        print(f"Sample {i} | Query: '{quer}' | Predicted: '{pred}' | True: '{true}' [{status}]")


# ---
# ---
# 
# ## IV. Text-to-Image RNN Model
# 
# In this task, your model receives a text query string ($5 \times 13$) as input and generates a sequence of 3 images ($3 \times 28 \times 28$) corresponding to the answer digits.
# 
# **Hints:**
# - Use a text LSTM encoder to produce a context vector.
# - The decoder can use `nn.LSTM` followed by deconvolutional layers (`nn.ConvTranspose2d`) to upscale feature maps into $28 \times 28$ images for each time step.
# 

## Your code: Implement and evaluate the Text-to-Image RNN model
class Text2ImageRNN(nn.Module):
    """
    Text-to-image RNN model: encodes an arithmetic query with an LSTM and
    generates a sequence of 3 MNIST-style 28x28 images. Each decoder time
    step produces a feature map that is upscaled to 28x28 via
    ConvTranspose2d layers. Each generated image is embedded and fed back
    as the next decoder input.
    """
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256,
                 max_target_len=3, image_size=28):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_target_len = max_target_len
        self.image_size = image_size

        # Encoder LSTM: reads the one-hot query sequence (B, 5, vocab_size)
        self.encoder = nn.LSTM(input_size=vocab_size, hidden_size=hidden_size,
                               batch_first=True)

        # Decoder LSTM: one step per generated image. Inputs are image
        # embeddings (or a zero <START> vector on the first step).
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size,
                               batch_first=True)

        # Project decoder hidden state -> initial 128 x 3 x 3 feature map
        self.fc_init = nn.Linear(hidden_size, 128 * 3 * 3)

        # Deconvolutional upsampling head: 3x3 -> 7x7 -> 14x14 -> 28x28
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=0),  # 3 -> 7
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # 7 -> 14
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),    # 14 -> 28
            nn.Sigmoid(),
        )

        # Embeds a generated image into a decoder input vector
        self.image_to_feature = nn.Linear(image_size * image_size, hidden_size)

    def generate_image(self, hidden_state):
        # hidden_state: (B, hidden_size) -> (B, 1, 28, 28)
        feat = self.fc_init(hidden_state)                       # (B, 1152)
        feat = feat.reshape(-1, 128, 3, 3)                      # (B, 128, 3, 3)
        return self.deconv(feat)                                # (B, 1, 28, 28)

    def forward(self, x):
        # x: (B, 5, vocab_size) one-hot query characters
        batch_size = x.size(0)

        # ---- Encode the query ----
        _, (h, c) = self.encoder(x)                             # (1, B, hidden)

        # ---- Decode: generate images one step at a time ----
        dec_in = torch.zeros(batch_size, 1, self.hidden_size, device=x.device)
        outputs = []
        for _ in range(self.max_target_len):
            out, (h, c) = self.decoder(dec_in, (h, c))          # (B, 1, hidden)
            img = self.generate_image(out.squeeze(1))           # (B, 1, 28, 28)
            outputs.append(img)
            dec_in = self.image_to_feature(img.reshape(batch_size, -1)).unsqueeze(1)

        # Stack over time: (B, 3, 1, 28, 28)
        return torch.stack(outputs, dim=1)


# ---- Data: text queries as input, image sequences as targets ----
X_text = X_text_onehot.clone().detach().float()          # (N, 5, vocab_size) input query
y_images = torch.tensor(y_img, dtype=torch.float32)      # (N, 3, 28, 28)
y_images = y_images.unsqueeze(2)                         # (N, 3, 1, 28, 28) targets

X_text_train, X_text_test, y_img_train, y_img_test = train_test_split(
    X_text,
    y_images,
    test_size=0.2,
    random_state=42
)

train_dataset = TensorDataset(X_text_train, y_img_train)
test_dataset = TensorDataset(X_text_test, y_img_test)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# Instantiate model, optimizer, and loss criterion
model = Text2ImageRNN(vocab_size=len(unique_characters), hidden_size=256).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
criterion = nn.BCELoss()   # BCELoss for Sigmoid

epochs = 50
for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for batch_x, batch_y in train_loader:        # x: (B,5,vocab), y: (B,3,1,28,28)
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        preds = model(batch_x)
        loss = criterion(preds, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch_x)
    scheduler.step()

    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            preds = model(batch_x)               # free-running generation
            test_loss += criterion(preds, batch_y).item() * len(batch_x)

    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {total_loss/len(train_dataset):.4f} "
          f"- Test BCE: {test_loss/len(test_dataset):.4f}")

# Inspect generated images on sample queries
model.eval()
with torch.no_grad():
    sample_queries = X_text_test[:8].to(device)      # (8, 5, vocab_size) one-hot
    generated = model(sample_queries)                # (8, 3, 1, 28, 28)

    decoded_queries = decode_labels(sample_queries.cpu())

    for i in range(8):
        fig, axes = plt.subplots(1, 3, figsize=(6, 2))
        for t in range(3):
            axes[t].imshow(generated[i, t, 0].cpu(), cmap='gray')
            axes[t].axis('off')
        fig.suptitle(f"Query: '{decoded_queries[i]}'")
        plt.show()


# ## V. Multi-Layer Architectures (stacked encoder LSTMs)
# 
# So far the encoder was a single LSTM layer; now we experiment with stacking multiple recurrent layers and stack two LSTM layers in the encoder (`num_layers=2` in `nn.LSTM`):

class MultiLayerText2TextRNN(nn.Module):
    """
    Encoder can have multiple stacked LSTM layers.
    """
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256, max_target_len=max_answer_length, num_layers=2): # Add num_layers=2
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_target_len = max_target_len
        self.num_layers = num_layers

        # Encoder: num_layers stacked LSTMs reading the query sequence of length 5
        self.encoder = nn.LSTM(input_size=vocab_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)

        # Decoder: unchanged, receives context vector repeated for 3 output steps
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)

        # Output projection to character vocabulary logits
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        # x: (Batch, seq_len=5, vocab_size=13)
        _, (h_n, _) = self.encoder(x)  # h_n: (num_layers, Batch, hidden_size)

        # Format context vector as the hidden state of the last top layer (Batch, 1, hidden_size)
        context = h_n[-1].unsqueeze(1)
        decoder_input = context.repeat(1, self.max_target_len, 1)  # (Batch, 3, hidden_size)

        # Decode
        decoder_out, _ = self.decoder(decoder_input)  # (Batch, 3, hidden_size)
        logits = self.fc(decoder_out)                 # (Batch, 3, vocab_size)
        return logits


def evaluate_accuracy(model, loader):
    """
    Returns (character accuracy, sequence accuracy) of the model on a data loader
    """
    model.eval()
    correct_chars, correct_sequences, total_sequences = 0, 0, 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            preds = torch.argmax(model(batch_x), dim=2)  # (Batch, 3)
            correct_chars += (preds == batch_y).sum().item()
            correct_sequences += (preds == batch_y).all(dim=1).sum().item()
            total_sequences += len(batch_x)
    return correct_chars / (total_sequences * max_answer_length), correct_sequences / total_sequences


def train_text_model(num_layers, test_size, epochs, seed=42):
    """
    Splits the data, trains a MultiLayerText2TextRNN and returns the model, the data loaders and the training history
    """
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_text_onehot, y_text_onehot, test_size=test_size, random_state=seed
    )
    train_loader = DataLoader(TensorDataset(X_train, torch.argmax(y_train, dim=2)), batch_size=128, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, torch.argmax(y_test, dim=2)), batch_size=128, shuffle=False)

    # Instantiate model, optimizer, and loss criterion (same settings as Section I)
    torch.manual_seed(seed)
    model = MultiLayerText2TextRNN(num_layers=num_layers).to(device)
    optimizer = optim.Adam(model.parameters(), lr=3e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
    criterion = nn.CrossEntropyLoss()

    history = {'train_loss': [], 'test_char_acc': [], 'test_seq_acc': []}
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)  # (Batch, 3, 13)
            loss = criterion(logits.view(-1, len(unique_characters)), batch_y.view(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        train_loss = total_loss / len(X_train)
        scheduler.step(train_loss)

        char_acc, seq_acc = evaluate_accuracy(model, test_loader)
        history['train_loss'].append(train_loss)
        history['test_char_acc'].append(char_acc)
        history['test_seq_acc'].append(seq_acc)

        # Print only a few epochs to keep the output short
        if (epoch + 1) % max(1, epochs // 6) == 0 or epoch == epochs - 1:
            print(f"[{num_layers} layer(s), train {1 - test_size:.0%}] Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} "
                  f"- Test Char Accuracy: {char_acc*100:.2f}% - Test Seq Accuracy: {seq_acc*100:.2f}%")

    return model, train_loader, test_loader, history


"""
How depth impacts representation learning.
We train the 1-layer and the 2-layer model on the 80/20 split and check the learning curves, and the encoder's hidden status.
"""

layer_options = [1, 2]
results = {}  # (num_layers, test_size) -> dict with model, loaders and history

for num_layers in layer_options:
    model, train_loader, test_loader, history = train_text_model(num_layers, test_size=0.2, epochs=30)
    results[(num_layers, 0.2)] = {'model': model, 'train_loader': train_loader,
                                  'test_loader': test_loader, 'history': history}
    print()

# Learning curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for num_layers in layer_options:
    history = results[(num_layers, 0.2)]['history']
    axes[0].plot(history['train_loss'], label=f'{num_layers} layer(s)')
    axes[1].plot([acc * 100 for acc in history['test_seq_acc']], label=f'{num_layers} layer(s)')

axes[0].set_title('Train loss (80/20 split)')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Cross-entropy loss')
axes[1].set_title('Test sequence accuracy (80/20 split)')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy (%)')
for ax in axes:
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()


from sklearn.decomposition import PCA

def get_encoder_states(model, loader):
    """
    Returns the final hidden state of every encoder layer for all queries in the loader,
    with shape (num_layers, N, hidden_size), and the decoded query strings.
    """
    model.eval()
    states, queries = [], []
    with torch.no_grad():
        for batch_x, _ in loader:
            _, (h_n, _) = model.encoder(batch_x.to(device))  # h_n: (num_layers, Batch, hidden_size)
            states.append(h_n.cpu())
            queries += decode_labels(batch_x)
    return torch.cat(states, dim=1).numpy(), queries

# Hidden states of the test queries for both models
states_1, queries = get_encoder_states(results[(1, 0.2)]['model'], results[(1, 0.2)]['test_loader'])
states_2, _ = get_encoder_states(results[(2, 0.2)]['model'], results[(2, 0.2)]['test_loader'])

# True answer of every query (computed with eval, as in create_data)
answers = np.array([eval(q) for q in queries])

panels = [(states_1[0], '1-layer model\n(layer 1 = context vector)'),
          (states_2[0], '2-layer model\nlayer 1'),
          (states_2[1], '2-layer model\nlayer 2 = context vector')]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (states, title) in zip(axes, panels):
    points = PCA(n_components=2).fit_transform(states)  # (N, 2)
    sc = ax.scatter(points[:, 0], points[:, 1], c=answers, cmap='coolwarm', s=4)
    ax.set_title(title)
    ax.set_xlabel('PC 1')
    ax.set_ylabel('PC 2')
fig.colorbar(sc, ax=axes, label='True answer')
plt.show()


"""
How depth impacts generalization. Train both models on less data: 50%, 25% and
10% of the queries, and test on all the remaining, unseen queries.
"""

test_sizes = [0.2, 0.5, 0.75, 0.9]  # i.e. train on 80%, 50%, 25%, 10% of the queries

for test_size in test_sizes[1:]:  # the 80/20 models were already trained in Experiment 1
    train_fraction = 1 - test_size
    epochs = int(round(30 * 0.8 / train_fraction))  # 48, 96, 240 epochs -> same number of updates
    for num_layers in layer_options:
        model, train_loader, test_loader, history = train_text_model(num_layers, test_size, epochs)
        results[(num_layers, test_size)] = {'model': model, 'train_loader': train_loader,
                                            'test_loader': test_loader, 'history': history}
        print()


print(f"{'Layers':>6} | {'Train size':>10} | {'Train Seq Acc':>13} | {'Test Char Acc':>13} | {'Test Seq Acc':>12} | {'Gap':>7}")
print('-' * 75)

summary = {}
for test_size in test_sizes:
    for num_layers in layer_options:
        res = results[(num_layers, test_size)]
        _, train_seq_acc = evaluate_accuracy(res['model'], res['train_loader'])
        test_char_acc, test_seq_acc = evaluate_accuracy(res['model'], res['test_loader'])
        summary[(num_layers, test_size)] = (train_seq_acc, test_char_acc, test_seq_acc)
        print(f"{num_layers:>6} | {1 - test_size:>10.0%} | {train_seq_acc*100:>12.2f}% | {test_char_acc*100:>12.2f}% | "
              f"{test_seq_acc*100:>11.2f}% | {(train_seq_acc - test_seq_acc)*100:>6.2f}")

# Plot train and test sequence accuracy against the size of the training set
train_percentages = [(1 - t) * 100 for t in test_sizes]
plt.figure(figsize=(7, 4))
for num_layers, color in zip(layer_options, ['tab:blue', 'tab:orange']):
    plt.plot(train_percentages, [summary[(num_layers, t)][0] * 100 for t in test_sizes],
             '--o', color=color, label=f'{num_layers} layer(s) - train')
    plt.plot(train_percentages, [summary[(num_layers, t)][2] * 100 for t in test_sizes],
             '-o', color=color, label=f'{num_layers} layer(s) - test')
plt.xlabel('Training set size (% of all queries)')
plt.ylabel('Sequence accuracy (%)')
plt.title('Train vs. test accuracy for 1 and 2 encoder layers')
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# Inspect predictions on sample queries of the hardest split (trained on 10%)
for num_layers in layer_options:
    model = results[(num_layers, 0.9)]['model']
    batch_x, batch_y = next(iter(results[(num_layers, 0.9)]['test_loader']))

    model.eval()
    with torch.no_grad():
        sample_inputs = batch_x[:10].to(device)
        sample_logits = model(sample_inputs)
        decoded_inputs = decode_labels(sample_inputs)
        decoded_preds = decode_labels(sample_logits)
        decoded_trues = decode_labels(F.one_hot(batch_y[:10], len(unique_characters)))

        print(f"\nSample Predictions ({num_layers} encoder layer(s), trained on 10%):")
        for query, pred, true in zip(decoded_inputs, decoded_preds, decoded_trues):
            status = "Correct" if pred == true else "Wrong"
            print(f"Query: '{query}' | Predicted: '{pred}' | True: '{true}' [{status}]")

