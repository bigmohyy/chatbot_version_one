import nltk
nltk.download('punkt_tab')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger_eng')
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from nltk import pos_tag, word_tokenize
import spacy
import json



nlp = spacy.load("en_core_web_sm")
def customize_stopwords(nlp, remove=None, add=None):
    """
    Customize the stopwords in a SpaCy model.
    
    Parameters:
    - nlp: spaCy language model
    - remove: list of words to remove from stopwords
    - add: list of words to add to stopwords
    """
    if remove is not None:
        for word in remove:
            nlp.vocab[word].is_stop = False
    
    if add is not None:
        for word in add:
            nlp.vocab[word].is_stop = True
    
    return nlp
  
  
# Words to keep (remove from stopwords)
words_to_keep = [
    'one', 'two', 'three', 'four', 'five', 'first', 'second', 
    "hundred", "sixty", "six", "twenty", "twelve", "forty", 
    "nine", "fifteen", "fifty", "ten", "third","I"
]

# Customize stopwords
nlp = customize_stopwords(nlp, remove=words_to_keep)

# Load spaCy model
def process_text_with_bio(sample):
    """
    Process a text sample with the following steps:
    1. Tokenize using spaCy
    2. Apply BIO tagging based on entities
    3. Extract lemmas 
    4. Filter stopwords
    
    Returns a dictionary with all processing results
    """
    sample["text"]=sample["text"].lower()
    # Process the text with SpaCy for tokenization and linguistic features
    doc = nlp(sample["text"])
    
    # 1. Tokenization
    tokens = [token.text for token in doc]
    
    # 2. Initialize BIO tags (all 'O' initially)
    bio_tags = ['O'] * len(tokens)
    
    # Apply BIO tagging for each entity
    if "entities" in sample:
        for entity in sample["entities"]:
            entity_type = entity["entity"]
            entity_value = entity["value"]
            
            # Find matches of the entity in tokens
            entity_tokens = nlp(entity_value)
            entity_token_texts = [token.text.lower() for token in entity_tokens]
            
            # Look for entity in document tokens
            for i in range(len(tokens) - len(entity_token_texts) + 1):
                match = True
                for j in range(len(entity_token_texts)):
                    # Case-insensitive matching
                    if tokens[i+j].lower() != entity_token_texts[j]:
                        match = False
                        break
                
                if match:
                    # Mark beginning token
                    bio_tags[i] = f"B-{entity_type}"
                    
                    # Mark inside tokens
                    for j in range(1, len(entity_token_texts)):
                        bio_tags[i+j] = f"I-{entity_type}"
    
    # 3. Get lemmas for each token
    lemmas = [token.lemma_ for token in doc]
    
    # 4. Filter out stopwords and get lemmas for non-stopword tokens
    non_stop_indices = [i for i, token in enumerate(doc) if not token.is_stop]
    non_stop_tokens = [tokens[i] for i in non_stop_indices]
    non_stop_lemmas = [lemmas[i] for i in non_stop_indices]
    non_stop_bio_tags = [bio_tags[i] for i in non_stop_indices]
    
    # Combine all information in a structured result
    result = {
        "original": sample["text"],
        "tokens": tokens,
        "bio_tags": bio_tags,
        "token_bio_pairs": list(zip(tokens, bio_tags)),
        "lemmas": lemmas,
        "pos_tags": [token.pos_ for token in doc],
        "entities": [(ent.text, ent.label_) for ent in doc.ents],
        "noun_chunks": [chunk.text for chunk in doc.noun_chunks],
        "non_stop_tokens": non_stop_tokens,
        "non_stop_lemmas": non_stop_lemmas,
        "non_stop_bio_tags": non_stop_bio_tags,
        "non_stop_token_bio_lemma": list(zip(non_stop_tokens, non_stop_bio_tags, non_stop_lemmas))
    }
    
    # Keep original entity data if it exists
    if "entities" in sample:
        result["original_entities"] = sample["entities"]
    
    return result


def process_new_question(question_text):
    """
    Process a new incoming question without predefined entity annotations.
    
    Parameters:
    - question_text: string containing the question to process
    
    Returns:
    - Dictionary with processed text features
    """
    question_text=question_text.lower()
    # Process the text with SpaCy
    doc = nlp(question_text)
    
    # 1. Tokenization
    tokens = [token.text for token in doc]
    
    # 2. Get lemmas for each token
    lemmas = [token.lemma_ for token in doc]
    
    # 3. Filter out stopwords
    non_stop_indices = [i for i, token in enumerate(doc) if not token.is_stop]
    non_stop_tokens = [tokens[i] for i in non_stop_indices]
    non_stop_lemmas = [lemmas[i] for i in non_stop_indices]
    
    # Combine all information in a structured result
    result = {
        "original": question_text,
        "tokens": tokens,
        "lemmas": lemmas,
        "pos_tags": [token.pos_ for token in doc],
        "entities": [(ent.text, ent.label_) for ent in doc.ents],
        "noun_chunks": [chunk.text for chunk in doc.noun_chunks],
        "non_stop_tokens": non_stop_tokens,
        "non_stop_lemmas": non_stop_lemmas
    }
    
    return result
lemmatizer = WordNetLemmatizer()

default_stopwords = set(stopwords.words('english'))

'''words_to_keep = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '0', 
                 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',
                 'first', 'second', 'third', 'fourth', 'fifth',
                 'hundred', 'thousand', 'million']'''

custom_stopwords = default_stopwords.copy()
for word in words_to_keep:
    if word in custom_stopwords:
        custom_stopwords.remove(word)

def get_wordnet_pos(tag):
    tag_dict = {
        'J': 'a',  # adjective
        'N': 'n',  # noun
        'V': 'v',  # verb
        'R': 'r'   # adverb
    }
    return tag_dict.get(tag[0].upper(), 'n')  # default to noun
  
  
def find_entity_spans(text, entity_value):
    """Find all occurrences of an entity in tokenized text"""
    text_lower = text.lower()
    entity_lower = entity_value.lower()
    
    # Simple string search (for exact matches)
    matches = []
    start = 0
    while True:
        start = text_lower.find(entity_lower, start)
        if start == -1:
            break
        end = start + len(entity_lower)
        matches.append((start, end))
        start = end
    
    return matches

def process_text_with_bio_nltk(sample):
    """
    Process a text sample with NLTK:
    1. Tokenize using NLTK
    2. Apply BIO tagging based on entities
    3. Extract lemmas with WordNet
    4. Filter stopwords
    
    Returns a dictionary with all processing results
    """
    # Get text from sample (handle both 'text' and 'question' keys)
    if "text" in sample:
        text = sample["text"]
    elif "question" in sample:
        text = sample["question"]
    else:
        raise KeyError("Sample doesn't contain 'text' or 'question' key")
    
    # 1. Tokenization with NLTK
    tokens = word_tokenize(text)
    
    # Get POS tags for better lemmatization
    pos_tags = pos_tag(tokens)
    
    # 2. Initialize BIO tags (all 'O' initially)
    bio_tags = ['O'] * len(tokens)
    
    # Apply BIO tagging for each entity
    if "entities" in sample:
        # First create a mapping from token position to character position
        char_index = 0
        token_spans = []
        
        for token in tokens:
            # Find token in original text (accounting for whitespace)
            while char_index < len(text) and text[char_index].isspace():
                char_index += 1
                
            # Record token span
            token_start = char_index
            token_end = token_start + len(token)
            token_spans.append((token_start, token_end))
            
            # Move to next position
            char_index = token_end
        
        # Now process each entity
        for entity in sample["entities"]:
            entity_type = entity["entity"]
            entity_value = entity["value"]
            
            # Use character positions if available in the entity
            if "start" in entity and "end" in entity:
                entity_start = entity["start"]
                entity_end = entity["end"]
                
                # Find which tokens overlap with the entity
                entity_tokens = []
                for i, (token_start, token_end) in enumerate(token_spans):
                    # Check for overlap
                    if token_end > entity_start and token_start < entity_end:
                        entity_tokens.append(i)
                
                # Apply BIO tags to the entity tokens
                if entity_tokens:
                    # First token gets B- tag
                    bio_tags[entity_tokens[0]] = f"B-{entity_type}"
                    
                    # Remaining tokens get I- tag
                    for i in entity_tokens[1:]:
                        bio_tags[i] = f"I-{entity_type}"
            else:
                # Fallback: try to find the entity by value
                # This is less reliable but works when character positions aren't available
                entity_tokens = entity_value.split()
                
                # Look for the sequence of tokens matching the entity value
                for i in range(len(tokens) - len(entity_tokens) + 1):
                    match = True
                    for j in range(len(entity_tokens)):
                        if tokens[i+j].lower() != entity_tokens[j].lower():
                            match = False
                            break
                    
                    if match:
                        # Mark beginning token
                        bio_tags[i] = f"B-{entity_type}"
                        
                        # Mark inside tokens
                        for j in range(1, len(entity_tokens)):
                            bio_tags[i+j] = f"I-{entity_type}"
    
    # 3. Lemmatize tokens using WordNet
    lemmas = [lemmatizer.lemmatize(token.lower(), get_wordnet_pos(tag)) 
              for token, (_, tag) in zip(tokens, pos_tags)]
    
    # 4. Filter out stopwords
    non_stop_indices = [i for i, token in enumerate(tokens) 
                         if token.lower() not in custom_stopwords and not token.lower() in '.,;:!?']
    non_stop_tokens = [tokens[i] for i in non_stop_indices]
    non_stop_lemmas = [lemmas[i] for i in non_stop_indices]
    non_stop_bio_tags = [bio_tags[i] for i in non_stop_indices]
    
    # Combine all information in a structured result
    result = {
        "original": text,
        "tokens": tokens,
        "bio_tags": bio_tags,
        "token_bio_pairs": list(zip(tokens, bio_tags)),
        "lemmas": lemmas,
        "pos_tags": [tag for _, tag in pos_tags],
        "non_stop_tokens": non_stop_tokens,
        "non_stop_lemmas": non_stop_lemmas,
        "non_stop_bio_tags": non_stop_bio_tags,
        "non_stop_token_bio_lemma": list(zip(non_stop_tokens, non_stop_bio_tags, non_stop_lemmas))
    }
    
    # Keep original entity data if it exists
    if "entities" in sample:
        result["original_entities"] = sample["entities"]
    
    return result

def process_new_question_nltk(question_text):
    """
    Process a new incoming question without predefined entity annotations.
    
    Parameters:
    - question_text: string containing the question to process
    
    Returns:
    - Dictionary with processed text features
    """
    # Tokenize with NLTK
    tokens = word_tokenize(question_text)
    
    # Get POS tags for better lemmatization
    pos_tags = pos_tag(tokens)
    
    # Lemmatize tokens using WordNet
    lemmas = [lemmatizer.lemmatize(token.lower(), get_wordnet_pos(tag)) 
              for token, (_, tag) in zip(tokens, pos_tags)]
    
    # Filter out stopwords
    non_stop_indices = [i for i, token in enumerate(tokens) 
                         if token.lower() not in custom_stopwords and not token.lower() in '.,;:!?']
    non_stop_tokens = [tokens[i] for i in non_stop_indices]
    non_stop_lemmas = [lemmas[i] for i in non_stop_indices]
    
    # Combine all information in a structured result
    result = {
        "original": question_text,
        "tokens": tokens,
        "lemmas": lemmas,
        "pos_tags": [tag for _, tag in pos_tags],
        "non_stop_tokens": non_stop_tokens,
        "non_stop_lemmas": non_stop_lemmas
    }
    
    return result

# Process a dataset file
def process_dataset(input_file, output_file):
    """Process an entire dataset and save to output file"""
    try:
        with open(input_file, 'r', encoding='utf-8') as file:
            data = json.load(file)
            
        # Process each sample
        processed_data = []
        error_samples = []
        
        for i, sample in enumerate(data):
            try:
                processed_sample = process_text_with_bio(sample)
                processed_data.append(processed_sample)
            except Exception as e:
                # Record the error and sample that caused it
                error_info = {
                    "index": i,
                    "sample": sample,
                    "error": str(e)
                }
                error_samples.append(error_info)
                print(f"Error processing sample #{i}: {str(e)}")
                print(f"Problematic sample: {sample}")
        
        # Save processed data
        with open(output_file, 'w', encoding='utf-8') as outfile:
            json.dump(processed_data, outfile, indent=2)
        
        # Save error samples if any
        if error_samples:
            error_file = output_file.replace('.json', '_errors.json')
            with open(error_file, 'w', encoding='utf-8') as errfile:
                json.dump(error_samples, errfile, indent=2)
            print(f"Found {len(error_samples)} problematic samples. Details saved to '{error_file}'")
            
        print(f"Successfully processed {len(processed_data)} out of {len(data)} samples")
        print(f"Results saved to '{output_file}'")
        
    except FileNotFoundError:
        print(f"Error: File '{input_file}' not found")
    except json.JSONDecodeError:
        print(f"Error: File '{input_file}' contains invalid JSON")
    except Exception as e:
        print(f"Error processing dataset: {str(e)}")

# Example usage with sample data
example_sample = {
    "text": "What religious developments occurred during Narmer's reign?",
    "entities": [
      {
        "entity": "PHARAOH",
        "value": "Narmer",
        "start": 47,
        "end": 53
      },
      {
        "entity": "RELIGIOUS_PRACTICES",
        "value": "religious developments",
        "start": 5,
        "end": 28,
        "parent": "PHARAOH"
      }
    ]
}

# Process and print the example
#processed_example = process_example(example_sample)



def process_dataset_nltk(input_file, output_file):
    """Process an entire dataset with NLTK and save to output file"""
    try:
        with open(input_file, 'r', encoding='utf-8') as file:
            data = json.load(file)
            
        # Process each sample
        processed_data = []
        error_samples = []
        
        for i, sample in enumerate(data):
            try:
                processed_sample = process_text_with_bio_nltk(sample)
                processed_data.append(processed_sample)
                
                # Print progress every 100 samples
                if (i + 1) % 100 == 0:
                    print(f"Processed {i + 1} samples...")
                    
            except Exception as e:
                # Record the error and sample that caused it
                error_info = {
                    "index": i,
                    "sample": sample,
                    "error": str(e)
                }
                error_samples.append(error_info)
                print(f"Error processing sample #{i}: {str(e)}")
                print(f"Problematic sample: {sample}")
        
        # Save processed data
        with open(output_file, 'w', encoding='utf-8') as outfile:
            json.dump(processed_data, outfile, indent=2)
        
        # Save error samples if any
        if error_samples:
            error_file = output_file.replace('.json', '_errors.json')
            with open(error_file, 'w', encoding='utf-8') as errfile:
                json.dump(error_samples, errfile, indent=2)
            print(f"Found {len(error_samples)} problematic samples. Details saved to '{error_file}'")
            
        print(f"Successfully processed {len(processed_data)} out of {len(data)} samples")
        print(f"Results saved to '{output_file}'")
        
    except FileNotFoundError:
        print(f"Error: File '{input_file}' not found")
    except json.JSONDecodeError:
        print(f"Error: File '{input_file}' contains invalid JSON")
    except Exception as e:
        print(f"Error processing dataset: {str(e)}")
        


# Load your JSON knowledge base
with open("./final_data/knowledge_base_final.json", "r",encoding='utf-8') as f:
    kb = json.load(f)


# Preprocess function
def preprocess_sentence(sentence):
    tokens = word_tokenize(sentence.lower())
    pos_tags = pos_tag(tokens)
    # print("poss_tags",pos_tags)
    lemmas = [lemmatizer.lemmatize(token.lower(),  get_wordnet_pos(tag)) for token, (_, tag) in zip(tokens, pos_tags)]
    non_stop_lemmas = [lemma for lemma in lemmas if lemma not in words_to_keep and lemma.isalnum()]
    return {"original_text": sentence, "tokens": tokens, "lemmas": lemmas, "non_stop_lemmas": non_stop_lemmas}

# Process the knowledge base
preprocessed_kb = {}
for pharaoh, sections in kb.items():
    preprocessed_kb[pharaoh] = {}
    for section, sentences in sections.items():
        preprocessed_kb[pharaoh][section] = [
            {**preprocess_sentence(sent), "metadata": {"pharaoh": pharaoh, "section": section}}
            for sent in sentences
        ]

# Save preprocessed knowledge base
with open("./final_data/preprocessed_knowledge_base_final.json", "w") as f:
    json.dump(preprocessed_kb, f, indent=2)
    
  
  
def main():
  # To process an entire dataset file, uncomment and modify the following:
  process_dataset('./final_data/questions_final.json', './final_data/processed_questions_final.json')
#   process_dataset_nltk('questions.json', 'processed_questions_nltk.json')
  
if __name__ == "__main__":
  main()  # Only runs when executed directly