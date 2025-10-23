import os
import json
import random
import nltk
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

class ChatbotModel(nn.Module):
    def __init__(self, input_size, output_size):
        super(ChatbotModel, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

class ProdigyDoiechi:
    def __init__(self, intents_path, function_executor=None, model_path="prodigy_doeichi.pth", dims_path="prodigy_dimensions.json", device=None):
        self.model = None
        self.intents_path = intents_path
        self.documents = []
        self.vocabulary = []
        self.intents = []
        self.intents_responses = {}
        self.function_executor = function_executor
        self.model_path = model_path
        self.dims_path = dims_path
        self.X = None
        self.y = None
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.confidence_threshold = 0.7

    @staticmethod
    def tokenize_and_lemmatize(text):
        lemmatizer = nltk.WordNetLemmatizer()
        words = nltk.word_tokenize(text)
        return [lemmatizer.lemmatize(word.lower()) for word in words]

    def bag_of_words(self, words):
        return [1 if word in words else 0 for word in self.vocabulary]

    def parse_intents(self):
        if os.path.exists(self.intents_path):
            with open(self.intents_path, 'r') as f:
                intents_data = json.load(f)
            for intent in intents_data['intents']:
                if intent['tag'] not in self.intents:
                    self.intents.append(intent['tag'])
                    self.intents_responses[intent['tag']] = intent['responses']
                for pattern in intent['patterns']:
                    pattern_words = self.tokenize_and_lemmatize(pattern)
                    self.vocabulary.extend(pattern_words)
                    self.documents.append((pattern_words, intent['tag']))
            self.vocabulary = sorted(set(self.vocabulary))

    def prepare_data(self):
        bags, indices = [], []
        for doc_words, doc_tag in self.documents:
            bag = self.bag_of_words(doc_words)
            intent_index = self.intents.index(doc_tag)
            bags.append(bag)
            indices.append(intent_index)
        self.X = np.array(bags)
        self.y = np.array(indices)

    def train_model(self, batch_size=8, lr=0.001, epochs=100):
        X_tensor = torch.tensor(self.X, dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(self.y, dtype=torch.long).to(self.device)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model = ChatbotModel(self.X.shape[1], len(self.intents)).to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        for epoch in range(epochs):
            running_loss = 0.0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            if epoch % 20 == 0:
                print(f"Epoch {epoch+1}/{epochs} | Loss: {running_loss / len(loader):.4f}")

    def save_model(self, model_path=None, dims_path=None):
        model_path = model_path or self.model_path
        dims_path = dims_path or self.dims_path
        
        torch.save(self.model.state_dict(), model_path)
        with open(dims_path, 'w') as f:
            json.dump({'input_size': self.X.shape[1], 'output_size': len(self.intents)}, f)

    def load_model(self, model_path=None, dims_path=None):
        model_path = model_path or self.model_path
        dims_path = dims_path or self.dims_path
        
        with open(dims_path, 'r') as f:
            dims = json.load(f)
        self.model = ChatbotModel(dims['input_size'], dims['output_size']).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))

    def process_message(self, input_message):
        words = self.tokenize_and_lemmatize(input_message)
        bag = self.bag_of_words(words)
        bag_tensor = torch.tensor([bag], dtype=torch.float32).to(self.device)

        self.model.eval()
        with torch.no_grad():
            predictions = self.model(bag_tensor)
            probabilities = torch.softmax(predictions, dim=1)
            confidence, predicted_index = torch.max(probabilities, 1)
            confidence = confidence.item()

        predicted_intent = self.intents[predicted_index.item()]

        if confidence < self.confidence_threshold:
            return None, confidence

        responses = self.intents_responses.get(predicted_intent, [])
        return random.choice(responses) if responses else None, confidence