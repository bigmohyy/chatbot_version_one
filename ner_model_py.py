import json
import os
import numpy as np
import torch
import torch.nn as nn
from torchcrf import CRF
from torch.utils.data import TensorDataset, DataLoader
from seqeval.metrics import f1_score, classification_report
from gensim.models import FastText
from sklearn.model_selection import train_test_split
from collections import Counter
import spacy
from preprocessing_py import process_text_with_bio
import pickle
print("Libraries imported!")

def load_questions():
  with open("processed_questions.json", "r") as f:
    raw_data = json.load(f)
  dataset = [(item["non_stop_lemmas"], item["non_stop_bio_tags"]) for item in raw_data]
  X = [pair[0] for pair in dataset]  
  y = [pair[1] for pair in dataset]
  return raw_data, X,y

def augment_data(X,y):
  rare_tags = {'B-CONTRADICTIONS', 'B-DEATH', 'B-SOCIAL_REFORMS', 'B-LEGACY'}
  augmented_X = []
  augmented_y = []
  for x, tags in zip(X, y):
      augmented_X.append(x)
      augmented_y.append(tags)
      if any(tag in rare_tags for tag in tags):
          entity_idx = next((i for i, tag in enumerate(tags) if tag.startswith('B-')), -1)
          if entity_idx != -1 and entity_idx < len(x): 
              if 'reign' in x:
                  new_x = ['what', 'did', x[entity_idx], 'rule', 'mean', '?']  
                  new_y = ['O', 'O', tags[entity_idx], 'O', 'O', 'O']  
                  augmented_X.append(new_x)
                  augmented_y.append(new_y)
              elif 'imply' in x:
                  new_x = ['what', 'suggest', x[entity_idx], 'action', '?']
                  new_y = ['O', 'O', tags[entity_idx], 'O', 'O']
                  augmented_X.append(new_x)
                  augmented_y.append(new_y)
  X = augmented_X
  y = augmented_y
  return X,y

def create_vocab(X,y):
  all_words = set(word for sentence in X for word in sentence)
  word2idx = {
        '<PAD>': 0,
        '<UNK>': 1,
        **{word: i+2 for i, word in enumerate(all_words)}  # Start from 2
    }
  print(f"Unique words: {len(word2idx)}")
  print("Sample word2idx:", dict(list(word2idx.items())[:5]))

  all_tags = set(tag for tags in y for tag in tags) 
  tag2idx = {tag: i for i, tag in enumerate(all_tags)}
  idx2tag = {i: tag for tag, i in tag2idx.items()}
  return word2idx,tag2idx,idx2tag

def convert_words_tags_to_indx(X,y,word2idx,tag2idx):
  X_idx = [[word2idx[word] for word in sentence] for sentence in X]
  y_idx = [[tag2idx[tag] for tag in tags] for tags in y]
  max_len = max(len(sentence) for sentence in X)
  return X_idx,y_idx, max_len

def pad_sequences(sequences, maxlen, padding='post', value=0):
    padded_seqs = []
    for seq in sequences:
        if len(seq) > maxlen:
            padded_seq = seq[:maxlen]
        else:
            padded_seq = seq + [value] * (maxlen - len(seq))
        padded_seqs.append(padded_seq)
    return np.array(padded_seqs)
  
def input_output_pad(X_idx,y_idx,max_len,tag2idx):
  X_padded = pad_sequences(X_idx, maxlen=max_len, padding='post', value=0)
  y_padded = pad_sequences(y_idx, maxlen=max_len, padding='post', value=tag2idx["O"])
  return X_padded,y_padded

class BiLSTM_CRF(nn.Module):
    def __init__(self, vocab_size, tagset_size, embedding_dim, hidden_dim, dropout_rate=0.6, embedding_matrix=None, weights=None):
        super(BiLSTM_CRF, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        if embedding_matrix is not None:
            self.embedding.weight = nn.Parameter(torch.tensor(embedding_matrix, dtype=torch.float32))
            self.embedding.weight.requires_grad = True
        self.input_dropout = nn.Dropout(dropout_rate)
        self.output_dropout = nn.Dropout(dropout_rate)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim // 2, num_layers=2, bidirectional=True, batch_first=True)
        self.hidden2tag = nn.Linear(hidden_dim, tagset_size)
        self.weights = weights  # Add weights as an attribute
        
        # CRF layer
        self.crf = CRF(tagset_size, batch_first=True)
    
    def forward(self, sentence):
        # Convert word indices to embeddings
        embeds = self.embedding(sentence)
        # Apply dropout to embeddings
        embeds = self.input_dropout(embeds)
        # Pass through BiLSTM
        lstm_out, _ = self.lstm(embeds)
        # Apply dropout to LSTM outputs
        lstm_out = self.output_dropout(lstm_out)
        # Map to tag space (emissions)
        tag_space = self.hidden2tag(lstm_out)
        return tag_space
    
    def loss(self, tag_space, tags, mask):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Weighted CRF loss (manual adjustment since torchcrf doesn't support weights natively)
        unweighted_loss = -self.crf(tag_space, tags, mask=mask)
        if self.weights is not None:
            # Apply weights to loss based on true tags
            batch_weights = torch.tensor([self.weights[tag.item()] for seq in tags for tag in seq], dtype=torch.float32).to(device)
            weighted_loss = unweighted_loss * batch_weights.mean()  # Average over batch
            return weighted_loss
        return unweighted_loss
    
    def predict(self, sentence, mask):
        # Get tag scores and decode the best tag sequence
        tag_space = self.forward(sentence)
        return self.crf.decode(tag_space, mask=mask)
# Define evaluation function
def evaluate(model, data_loader, idx2tag):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for batch in data_loader:
            sentence, tags = batch
            sentence = sentence.to(device)
            mask = (sentence != 0).bool().to(device)
            
            # Get predicted tag sequences
            pred_tags = model.predict(sentence, mask=mask)
            
            # Convert tag indices back to tag names
            tags_cpu = tags.cpu().numpy()
            
            # For each sentence in the batch
            for i in range(len(pred_tags)):
                length = sum(mask[i].cpu().numpy())
                true_tags = [idx2tag[t] for t in tags_cpu[i][:length]]
                predicted_tags = [idx2tag[t] for t in pred_tags[i][:length]]
                
                y_true.append(true_tags)
                y_pred.append(predicted_tags)
    
    # Calculate F1 score using seqeval
    f1 = f1_score(y_true, y_pred)
    report = classification_report(y_true, y_pred)
    print(report)
    
    return f1

def predict_tags(model, non_stop_lemmas, word2idx, idx2tag, max_len):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Ensure we have at least one valid token
    if not non_stop_lemmas:
        non_stop_lemmas = ['<UNK>']  # Fallback
        
    # Convert tokens to indices (use 0 for padding, len(word2idx)+1 for unknown)
    word_indices = [word2idx.get(lemma, word2idx['<UNK>']) for lemma in non_stop_lemmas]
    
    # Pad/truncate
    if len(word_indices) < max_len:
        word_indices = word_indices + [0] * (max_len - len(word_indices))
    else:
        word_indices = word_indices[:max_len]
    
    # Create mask (1 for real tokens, 0 for padding)
    mask = [1 if idx != 0 else 0 for idx in word_indices]
    
    # Convert to tensors
    sentence_tensor = torch.tensor([word_indices], dtype=torch.long).to(device)
    mask = torch.tensor([mask], dtype=torch.uint8).to(device)
    
    model.eval()
    with torch.no_grad():
        pred_tags = model.predict(sentence_tensor, mask=mask)[0]
    predicted_tags = [idx2tag[t] for t in pred_tags[:len(non_stop_lemmas)]]
    return list(zip(non_stop_lemmas, predicted_tags))

def main():
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  raw_data, X_raw, y_raw = load_questions()
  X,y = augment_data(X_raw,y_raw)
  word2idx,tag2idx, idx2tag = create_vocab(X,y)
  X_idx,y_idx, max_len = convert_words_tags_to_indx(X,y,word2idx,tag2idx)
  X_padded, y_padded = input_output_pad(X_idx=X_idx,y_idx=y_idx,max_len=max_len,tag2idx=tag2idx)
  X_train, X_test, y_train, y_test = train_test_split(X_padded, y_padded, test_size=0.2, random_state=42)
  embedding_dim = 100
  fasttext_model_one = FastText.load("fasttext_model_runOne.model")
  vocab_size = len(word2idx) + 1  # +1 for padding (0)
  embedding_matrix = np.zeros((vocab_size, embedding_dim))
  for word, idx in word2idx.items():
      if word in fasttext_model_one.wv:
          embedding_matrix[idx] = fasttext_model_one.wv[word]
  # Replace the class weights computation
  tag_counts = Counter(tag for tags in y for tag in tags)
  total_tags = sum(tag_counts.values())
  # Increase weight for rare tags (e.g., count < 50)
  class_weights = {tag: (total_tags / (len(tag_counts) * count)) * (5 if count < 50 else 1) 
                  for tag, count in tag_counts.items()}
  weights_tensor = torch.tensor([class_weights[idx2tag[i]] for i in range(len(tag2idx))], 
                                dtype=torch.float32).to(device)
  # Convert NumPy arrays to PyTorch tensors
  X_train_tensor = torch.tensor(X_train, dtype=torch.long)
  y_train_tensor = torch.tensor(y_train, dtype=torch.long)
  X_test_tensor = torch.tensor(X_test, dtype=torch.long)
  y_test_tensor = torch.tensor(y_test, dtype=torch.long)

  # Create datasets
  train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
  test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

  # Create data loaders
  batch_size = 16
  train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
  test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

  # Model parameters
  hidden_dim = 128
  model = BiLSTM_CRF(vocab_size=vocab_size, 
                    tagset_size=len(tag2idx), 
                    embedding_dim=embedding_dim, 
                    hidden_dim=hidden_dim, 
                    embedding_matrix=embedding_matrix,
                    weights=weights_tensor)

  model.to(device)

  # Define optimizer
  optimizer = torch.optim.Adam(model.parameters(), lr=0.0005,weight_decay=1e-5)

  # Training loop with evaluation
  num_epochs = 25
  best_f1 = 0
  patience = 3
  no_improve = 0
  for epoch in range(num_epochs):
      model.train()
      total_loss = 0
      for batch in train_loader:
          sentence, tags = batch
          sentence = sentence.to(device)
          tags = tags.to(device)
          mask = (sentence != 0).bool().to(device)
          model.zero_grad()
          tag_space = model(sentence)
          loss = model.loss(tag_space, tags, mask=mask)
          loss.backward()
          torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  
          optimizer.step()
          total_loss += loss.item()
      avg_loss = total_loss / len(train_loader)
      print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
      
      current_f1 = evaluate(model, test_loader, idx2tag)
      print(f"Test F1-score: {current_f1:.4f}")
      
      if current_f1 > best_f1:
          best_f1 = current_f1
          torch.save(model.state_dict(), "best_bilstm_crf_model.pt")
          print(f"New best model saved with F1: {best_f1:.4f}")
          no_improve = 0
      else:
          no_improve += 1
          print(f"No improvement for {no_improve} epochs")
          if no_improve >= patience:
              print("Early stopping triggered!")
              break

  model.load_state_dict(torch.load("best_bilstm_crf_model.pt"))
  final_f1 = evaluate(model, test_loader, idx2tag)
  sample = {"text" : "How did Seti I contribute to the New Kingdom's prosperity"}
  result = process_text_with_bio(sample)
  non_stop_lemmas = result["non_stop_lemmas"]
  predictions = predict_tags(model,non_stop_lemmas=non_stop_lemmas,word2idx=word2idx,idx2tag=idx2tag,max_len=14)
  print("Predicted tags:")
  for token, tag in predictions:
    print(f"{token}\t{tag}")

if __name__ == "__main__":
  main()  # Only runs when executed directly