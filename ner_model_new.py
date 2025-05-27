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
    with open("processed_questions_lower.json", "r") as f:
        raw_data = json.load(f)
    dataset = [(item["non_stop_lemmas"], item["non_stop_bio_tags"]) for item in raw_data]
    X = [pair[0] for pair in dataset]  
    y = [pair[1] for pair in dataset]
    return raw_data, X, y

def create_pharaoh_dataset(X, y):
    """Create dataset for pharaoh detection only (PHARAOH vs O)"""
    pharaoh_y = []
    for tags in y:
        pharaoh_tags = []
        for tag in tags:
            if tag == 'B-PHARAOH' or tag == 'I-PHARAOH':
                pharaoh_tags.append(tag)
            else:
                pharaoh_tags.append('O')
        pharaoh_y.append(pharaoh_tags)
    return X, pharaoh_y

def create_entity_dataset(X, y):
    """Create dataset for non-pharaoh entities only"""
    entity_y = []
    for tags in y:
        entity_tags = []
        for tag in tags:
            if tag.startswith('B-PHARAOH') or tag.startswith('I-PHARAOH'):
                entity_tags.append('O')  # Replace pharaoh tags with O
            else:
                entity_tags.append(tag)
        entity_y.append(entity_tags)
    return X, entity_y

def augment_data(X, y, model_type="entity"):
    """Augment data with focus on rare tags"""
    if model_type == "pharaoh":
        # For pharaoh model, no specific augmentation needed
        return X, y
    
    # For entity model, focus on rare non-pharaoh tags
    rare_tags = {'B-CONTRADICTIONS', 'B-DEATH', 'B-SOCIAL_REFORMS', 'B-LEGACY'}
    augmented_X = []
    augmented_y = []
    
    for x, tags in zip(X, y):
        augmented_X.append(x)
        augmented_y.append(tags)
        
        if any(tag in rare_tags for tag in tags):
            entity_idx = next((i for i, tag in enumerate(tags) if tag.startswith('B-') and not tag.startswith('B-PHARAOH')), -1)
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
    
    return augmented_X, augmented_y

def create_vocab(X, y):
    all_words = set(word for sentence in X for word in sentence)
    word2idx = {
        '<PAD>': 0,
        '<UNK>': 1,
        **{word: i+2 for i, word in enumerate(all_words)}
    }
    print(f"Unique words: {len(word2idx)}")
    
    all_tags = set(tag for tags in y for tag in tags) 
    tag2idx = {tag: i for i, tag in enumerate(all_tags)}
    idx2tag = {i: tag for tag, i in tag2idx.items()}
    return word2idx, tag2idx, idx2tag

def convert_words_tags_to_indx(X, y, word2idx, tag2idx):
    X_idx = [[word2idx[word] for word in sentence] for sentence in X]
    y_idx = [[tag2idx[tag] for tag in tags] for tags in y]
    max_len = max(len(sentence) for sentence in X)
    return X_idx, y_idx, max_len

def pad_sequences(sequences, maxlen, padding='post', value=0):
    padded_seqs = []
    for seq in sequences:
        if len(seq) > maxlen:
            padded_seq = seq[:maxlen]
        else:
            padded_seq = seq + [value] * (maxlen - len(seq))
        padded_seqs.append(padded_seq)
    return np.array(padded_seqs)
  
def input_output_pad(X_idx, y_idx, max_len, tag2idx):
    X_padded = pad_sequences(X_idx, maxlen=max_len, padding='post', value=0)
    y_padded = pad_sequences(y_idx, maxlen=max_len, padding='post', value=tag2idx["O"])
    return X_padded, y_padded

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
        self.weights = weights
        self.crf = CRF(tagset_size, batch_first=True)
    
    def forward(self, sentence):
        embeds = self.embedding(sentence)
        embeds = self.input_dropout(embeds)
        lstm_out, _ = self.lstm(embeds)
        lstm_out = self.output_dropout(lstm_out)
        tag_space = self.hidden2tag(lstm_out)
        return tag_space
    
    def loss(self, tag_space, tags, mask):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        unweighted_loss = -self.crf(tag_space, tags, mask=mask)
        if self.weights is not None:
            batch_weights = torch.tensor([self.weights[tag.item()] for seq in tags for tag in seq], dtype=torch.float32).to(device)
            weighted_loss = unweighted_loss * batch_weights.mean()
            return weighted_loss
        return unweighted_loss
    
    def predict(self, sentence, mask):
        tag_space = self.forward(sentence)
        return self.crf.decode(tag_space, mask=mask)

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
            pred_tags = model.predict(sentence, mask=mask)
            tags_cpu = tags.cpu().numpy()
            
            for i in range(len(pred_tags)):
                length = sum(mask[i].cpu().numpy())
                true_tags = [idx2tag[t] for t in tags_cpu[i][:length]]
                predicted_tags = [idx2tag[t] for t in pred_tags[i][:length]]
                y_true.append(true_tags)
                y_pred.append(predicted_tags)
    
    f1 = f1_score(y_true, y_pred)
    report = classification_report(y_true, y_pred)
    print(report)
    return f1

def create_embedding_matrix(word2idx, fasttext_model, embedding_dim):
    """Create embedding matrix for the specific vocabulary"""
    vocab_size = len(word2idx)
    embedding_matrix = np.zeros((vocab_size, embedding_dim))
    
    for word, idx in word2idx.items():
        if word in ['<PAD>', '<UNK>']:
            # Initialize special tokens with random values
            embedding_matrix[idx] = np.random.normal(0, 0.1, embedding_dim)
        else:
            try:
                # Try to get embedding from FastText model
                embedding_matrix[idx] = fasttext_model.wv[word]
            except KeyError:
                # If word not in FastText, initialize randomly
                embedding_matrix[idx] = np.random.normal(0, 0.1, embedding_dim)
    
    return embedding_matrix

def train_model(X, y, model_name, fasttext_model, embedding_dim=100, hidden_dim=128):
    """Train a single model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    word2idx, tag2idx, idx2tag = create_vocab(X, y)
    vocab_size = len(word2idx)
    
    # Create embedding matrix for this specific vocabulary
    embedding_matrix = create_embedding_matrix(word2idx, fasttext_model, embedding_dim)
    
    X_idx, y_idx, max_len = convert_words_tags_to_indx(X, y, word2idx, tag2idx)
    X_padded, y_padded = input_output_pad(X_idx=X_idx, y_idx=y_idx, max_len=max_len, tag2idx=tag2idx)
    
    X_train, X_test, y_train, y_test = train_test_split(X_padded, y_padded, test_size=0.2, random_state=42)
    
    # Calculate class weights
    tag_counts = Counter(tag for tags in y for tag in tags)
    total_tags = sum(tag_counts.values())
    class_weights = {tag: (total_tags / (len(tag_counts) * count)) * (3 if count < 50 else 1) 
                    for tag, count in tag_counts.items()}
    weights_tensor = torch.tensor([class_weights[idx2tag[i]] for i in range(len(tag2idx))], 
                                dtype=torch.float32).to(device)
    
    # Convert to tensors and create data loaders
    X_train_tensor = torch.tensor(X_train, dtype=torch.long)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    X_test_tensor = torch.tensor(X_test, dtype=torch.long)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    batch_size = 16
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize model
    model = BiLSTM_CRF(vocab_size=vocab_size, 
                      tagset_size=len(tag2idx), 
                      embedding_dim=embedding_dim, 
                      hidden_dim=hidden_dim, 
                      embedding_matrix=embedding_matrix,
                      weights=weights_tensor)
    model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-5)
    
    # Training loop
    num_epochs = 25
    best_f1 = 0
    patience = 3
    no_improve = 0
    
    print(f"\nTraining {model_name} model...")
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
            torch.save({
                'model_state_dict': model.state_dict(),
                'word2idx': word2idx,
                'tag2idx': tag2idx,
                'idx2tag': idx2tag,
                'max_len': max_len,
                'vocab_size': vocab_size,
                'tagset_size': len(tag2idx),
                'embedding_dim': embedding_dim,
                'hidden_dim': hidden_dim
            }, f"best_{model_name}_model_lower.pt")
            print(f"New best {model_name} model saved with F1: {best_f1:.4f}")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping triggered!")
                break
    
    return f"best_{model_name}_model_lower.pt", word2idx, tag2idx, idx2tag, max_len

def predict_with_two_models(pharaoh_model_path, entity_model_path, non_stop_lemmas):
    """Use both models to predict tags"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load pharaoh model
    pharaoh_checkpoint = torch.load(pharaoh_model_path, map_location=device)
    pharaoh_model = BiLSTM_CRF(
        vocab_size=pharaoh_checkpoint['vocab_size'],
        tagset_size=pharaoh_checkpoint['tagset_size'],
        embedding_dim=pharaoh_checkpoint['embedding_dim'],
        hidden_dim=pharaoh_checkpoint['hidden_dim']
    )
    pharaoh_model.load_state_dict(pharaoh_checkpoint['model_state_dict'])
    pharaoh_model.to(device)
    pharaoh_model.eval()
    
    # Load entity model
    entity_checkpoint = torch.load(entity_model_path, map_location=device)
    entity_model = BiLSTM_CRF(
        vocab_size=entity_checkpoint['vocab_size'],
        tagset_size=entity_checkpoint['tagset_size'],
        embedding_dim=entity_checkpoint['embedding_dim'],
        hidden_dim=entity_checkpoint['hidden_dim']
    )
    entity_model.load_state_dict(entity_checkpoint['model_state_dict'])
    entity_model.to(device)
    entity_model.eval()
    
    # Get predictions from pharaoh model
    pharaoh_word2idx = pharaoh_checkpoint['word2idx']
    pharaoh_idx2tag = pharaoh_checkpoint['idx2tag']
    pharaoh_max_len = pharaoh_checkpoint['max_len']
    
    pharaoh_predictions = predict_tags_single_model(
        pharaoh_model, non_stop_lemmas, pharaoh_word2idx, pharaoh_idx2tag, pharaoh_max_len
    )
    
    # Get predictions from entity model
    entity_word2idx = entity_checkpoint['word2idx']
    entity_idx2tag = entity_checkpoint['idx2tag']
    entity_max_len = entity_checkpoint['max_len']
    
    entity_predictions = predict_tags_single_model(
        entity_model, non_stop_lemmas, entity_word2idx, entity_idx2tag, entity_max_len
    )
    
    # Combine predictions
    combined_predictions = []
    max_len = max(len(pharaoh_predictions), len(entity_predictions))
    
    for i in range(max_len):
        if i < len(pharaoh_predictions):
            token = pharaoh_predictions[i][0]
            pharaoh_tag = pharaoh_predictions[i][1]
        else:
            token = entity_predictions[i][0] if i < len(entity_predictions) else '<UNK>'
            pharaoh_tag = 'O'
            
        if i < len(entity_predictions):
            entity_tag = entity_predictions[i][1]
        else:
            entity_tag = 'O'
        
        # If pharaoh model predicts a pharaoh tag, use it; otherwise use entity model prediction
        if pharaoh_tag.startswith('B-PHARAOH') or pharaoh_tag.startswith('I-PHARAOH'):
            final_tag = pharaoh_tag
        else:
            final_tag = entity_tag
        
        combined_predictions.append((token, final_tag))
    
    return combined_predictions

def predict_tags_single_model(model, non_stop_lemmas, word2idx, idx2tag, max_len):
    """Predict tags using a single model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if not non_stop_lemmas:
        non_stop_lemmas = ['<UNK>']
        
    word_indices = [word2idx.get(lemma, word2idx.get('<UNK>', 1)) for lemma in non_stop_lemmas]
    
    if len(word_indices) < max_len:
        word_indices = word_indices + [0] * (max_len - len(word_indices))
    else:
        word_indices = word_indices[:max_len]
    
    mask = [1 if idx != 0 else 0 for idx in word_indices]
    
    sentence_tensor = torch.tensor([word_indices], dtype=torch.long).to(device)
    mask = torch.tensor([mask], dtype=torch.bool).to(device)  # Changed from uint8 to bool
    
    with torch.no_grad():
        pred_tags = model.predict(sentence_tensor, mask=mask)[0]
    
    predicted_tags = [idx2tag[t] for t in pred_tags[:len(non_stop_lemmas)]]
    return list(zip(non_stop_lemmas, predicted_tags))

def main():
    # Load data
    raw_data, X_raw, y_raw = load_questions()
    
    # Create pharaoh dataset
    X_pharaoh, y_pharaoh = create_pharaoh_dataset(X_raw, y_raw)
    X_pharaoh, y_pharaoh = augment_data(X_pharaoh, y_pharaoh, model_type="pharaoh")
    
    # Create entity dataset (non-pharaoh entities)
    X_entity, y_entity = create_entity_dataset(X_raw, y_raw)
    X_entity, y_entity = augment_data(X_entity, y_entity, model_type="entity")
    
    # Load FastText model for embeddings
    embedding_dim = 100
    fasttext_model_one = FastText.load("fasttext_model_runOne.model")
    
    # Train pharaoh model
    pharaoh_model_path, pharaoh_word2idx, pharaoh_tag2idx, pharaoh_idx2tag, pharaoh_max_len = train_model(
        X_pharaoh, y_pharaoh, "pharaoh", fasttext_model_one, embedding_dim
    )
    
    # Train entity model
    entity_model_path, entity_word2idx, entity_tag2idx, entity_idx2tag, entity_max_len = train_model(
        X_entity, y_entity, "entity", fasttext_model_one, embedding_dim
    )
    
    # Test the combined model
    sample = {"text": "How did Seti I contribute to the New Kingdom's prosperity"}
    result = process_text_with_bio(sample)
    non_stop_lemmas = result["non_stop_lemmas"]
    
    print("\n" + "="*50)
    print("COMBINED MODEL PREDICTIONS:")
    print("="*50)
    
    combined_predictions = predict_with_two_models(pharaoh_model_path, entity_model_path, non_stop_lemmas)
    
    print("Token\t\tPredicted Tag")
    print("-" * 30)
    for token, tag in combined_predictions:
        print(f"{token}\t\t{tag}")

if __name__ == "__main__":
    main()