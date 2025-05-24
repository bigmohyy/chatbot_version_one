import json
import random
import time
from datasets import load_dataset, enable_caching
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
import torch
import numpy as np
import faiss
from tenacity import retry, stop_after_attempt, wait_exponential
import re
from concurrent.futures import ProcessPoolExecutor

# Configuration
TARGET_SIZE = 250000
DATASET_SPLITS = {
    "natural_questions": 200000,
    "trivia_qa": 50000,
    "hotpot_qa": 50000,
    "ai2_arc": 50000
}

# Enable caching to avoid re-downloads
enable_caching()

# Conversational prefixes
FACTUAL_PREFIXES = [
    "That's a great question! Let me tell you: ",
    "I'm happy to answer that! Here's the info: ",
    "Good one! Here's what I know: ",
    "Let's get right to it: ",
    "Great choice! Here's the answer: ",
    "I love a straightforward question! Here it is: ",
    "Nice one! Here's the scoop: ",
    "I'm thrilled to answer this! Here we go: "
]

INTERPRETIVE_PREFIXES = [
    "What a thought-provoking question! Let's dive in: ",
    "I love this topic! Here's the insight: ",
    "I know this can be complex, here's the explanation: ",
    "This is fascinating! Let me break it down: ",
    "Such a deep question! Here's my take: ",
    "I'm excited to explore this! Here's why: ",
    "Wow, that's a great one! Let's unpack it: ",
    "This deserves a deep dive! Here's the story: "
]

# Initialize model for deduplication - using a faster, smaller model
model = SentenceTransformer('paraphrase-MiniLM-L3-v2', 
                          device='cuda' if torch.cuda.is_available() else 'cpu')

def is_interpretive_question(question):
    """Check if a question is interpretive based on keywords."""
    keywords = r'\b(why|how|significance|impact|reason|role|effect|importance|contribution|context|purpose|influence)\b'
    return bool(re.search(keywords, question.lower()))

def is_valid_pair(question, answer):
    """Check if a QA pair is valid"""
    if not (question and answer and len(answer) > 30):
        return False
    
    # Check for apology or uncertainty phrases
    negative_phrases = ["sorry", "i don't know", "i cannot", "i can't provide"]
    if any(phrase in answer.lower() for phrase in negative_phrases):
        return False
        
    return True

def throttled_load_dataset(*args, **kwargs):
    """Add throttling to prevent rate limiting"""
    max_retries = 5
    retry_delay = 30
    
    for attempt in range(max_retries):
        try:
            return load_dataset(*args, **kwargs)
        except Exception as e:
            if "429" in str(e) or "timeout" in str(e).lower():
                if attempt < max_retries - 1:
                    sleep_time = retry_delay * (2 ** attempt)
                    print(f"Rate limited, waiting {sleep_time}s before retry {attempt+1}/{max_retries}")
                    time.sleep(sleep_time)
                else:
                    raise
            else:
                raise

@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=4, max=60))
def process_natural_questions(max_pairs):
    """Process Natural Questions with rate limiting and retries - fixed streaming issue"""
    try:
        # Remove streaming to avoid the parallel processing issue
        dataset = load_dataset("natural_questions", split="train")
        dataset = dataset.shuffle(seed=42).select(range(min(len(dataset), max_pairs * 2)))
        pairs = []
        
        for item in tqdm(dataset, desc="Processing NQ"):
            try:
                question = item["question"]["text"]
                answer = None
                
                # Directly extract short answer if available
                if item["annotations"]["short_answers"] and item["annotations"]["short_answers"][0]["text"]:
                    answer = item["annotations"]["short_answers"][0]["text"]
                # Otherwise try long answer
                elif item["annotations"]["long_answer"] and item["annotations"]["long_answer"][0]["text"]:
                    answer = item["annotations"]["long_answer"][0]["text"]
                
                if answer and is_valid_pair(question, answer):
                    pairs.append(format_qa_pair(question, answer, "natural_questions"))
                    
                if len(pairs) >= max_pairs:
                    break
                    
            except Exception as e:
                print(f"Error processing NQ item: {str(e)}")
                continue
        
        return pairs[:max_pairs]
    except Exception as e:
        print(f"Error in NQ processing: {str(e)}")
        time.sleep(10)
        raise

def process_trivia_qa(max_pairs):
    """Process TriviaQA with answer normalization"""
    try:
        dataset = throttled_load_dataset("trivia_qa", "rc", split="train")
        dataset = dataset.shuffle(seed=42).select(range(min(len(dataset), max_pairs * 2)))
        pairs = []
        
        for item in tqdm(dataset, desc="Processing TriviaQA"):
            try:
                question = item["question"]
                answer = item["answer"]["value"]
                
                if is_valid_pair(question, answer):
                    pairs.append(format_qa_pair(question, answer, "trivia_qa"))
                    
                if len(pairs) >= max_pairs:
                    break
            except Exception as e:
                print(f"Error processing TriviaQA item: {str(e)}")
                continue
                
        return pairs[:max_pairs]
    except Exception as e:
        print(f"Error in TriviaQA processing: {str(e)}")
        return []

def process_hotpot_qa(max_pairs):
    """Process HotpotQA with multi-hop support"""
    try:
        # Add trust_remote_code=True
        dataset = throttled_load_dataset("hotpot_qa", "distractor", split="train", trust_remote_code=True)
        dataset = dataset.shuffle(seed=42).select(range(min(len(dataset), max_pairs * 2)))
        pairs = []
        
        for item in tqdm(dataset, desc="Processing HotpotQA"):
            try:
                question = item["question"]
                answer = item["answer"]
                
                if is_valid_pair(question, answer):
                    pairs.append(format_qa_pair(question, answer, "hotpot_qa"))
                    
                if len(pairs) >= max_pairs:
                    break
            except Exception as e:
                print(f"Error processing HotpotQA item: {str(e)}")
                continue
                
        return pairs[:max_pairs]
    except Exception as e:
        print(f"Error in HotpotQA processing: {str(e)}")
        return []

def process_arc(max_pairs):
    """Process ARC Challenge with science focus"""
    try:
        dataset = throttled_load_dataset("ai2_arc", "ARC-Challenge", split="train")
        dataset = dataset.shuffle(seed=42).select(range(min(len(dataset), max_pairs * 2)))
        pairs = []
        
        for item in tqdm(dataset, desc="Processing ARC"):
            try:
                question = item["question"]
                choices = item["choices"]["text"]
                answer_key = item["answerKey"]
                
                # Add safeguards for index access
                if not choices or answer_key not in "ABCDE" or ord(answer_key) - ord('A') >= len(choices):
                    continue
                    
                answer = choices[ord(answer_key) - ord('A')]  # Convert 'A'->0, 'B'->1 etc.
                
                if is_valid_pair(question, answer):
                    pairs.append(format_qa_pair(question, answer, "arc"))
                    
                if len(pairs) >= max_pairs:
                    break
            except Exception as e:
                print(f"Error processing ARC item: {str(e)}")
                continue
                
        return pairs[:max_pairs]
    except Exception as e:
        print(f"Error in ARC processing: {str(e)}")
        return []

def format_qa_pair(question, answer, source):
    """Apply conversational formatting"""
    prefixes = INTERPRETIVE_PREFIXES if is_interpretive_question(question) else FACTUAL_PREFIXES
    return {
        "question": question,
        "answer": f"{random.choice(prefixes)}{answer}",
        "source": source
    }

def deduplicate(pairs, threshold=0.9):
    """Efficient deduplication using FAISS with optimized approach"""
    print("Starting deduplication...")
    
    if not pairs:
        print("No pairs to deduplicate")
        return []
    
    # Generate embeddings in batches
    questions = [p["question"] for p in pairs]
    batch_size = 512
    embeddings = []
    
    for i in range(0, len(questions), batch_size):
        batch = questions[i:i+batch_size]
        embeddings.append(model.encode(batch, show_progress_bar=True))
    
    embeddings = np.vstack(embeddings).astype('float32')
    
    # FAISS index for fast search
    index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    
    # Find duplicates
    unique_indices = set()
    to_process = set(range(len(embeddings)))
    
    for i in tqdm(range(len(embeddings)), desc="Deduplicating"):
        if i in to_process:
            # Find semantically similar questions
            D, I = index.search(embeddings[i:i+1], 10)  # Search for 10 nearest neighbors
            unique_indices.add(i)  # Keep the current question
            
            # Remove semantically similar items from processing list
            for j, score in zip(I[0], D[0]):
                if score > threshold and j != i and j in to_process:
                    to_process.remove(j)
    
    return [pairs[i] for i in sorted(unique_indices)]

def build_dataset():
    """Main dataset construction pipeline with sequential processing to avoid rate limits"""
    print(f"Building dataset with target size: {TARGET_SIZE:,}")
    
    # Process datasets sequentially to avoid rate limiting
    # Start with smaller datasets first
    datasets = {}
    
    print("\nProcessing ARC...")
    datasets["arc"] = process_arc(DATASET_SPLITS["ai2_arc"])
    print(f"Collected {len(datasets['arc'])} pairs from ARC")
    
    print("\nProcessing TriviaQA...")
    datasets["trivia"] = process_trivia_qa(DATASET_SPLITS["trivia_qa"])
    print(f"Collected {len(datasets['trivia'])} pairs from TriviaQA")
    
    print("\nProcessing HotpotQA...")
    datasets["hotpot"] = process_hotpot_qa(DATASET_SPLITS["hotpot_qa"])
    print(f"Collected {len(datasets['hotpot'])} pairs from HotpotQA")
    
    # Process Natural Questions last, as it's the largest and most likely to hit rate limits
    print("\nProcessing Natural Questions...")
    datasets["nq"] = process_natural_questions(DATASET_SPLITS["natural_questions"])
    print(f"Collected {len(datasets['nq'])} pairs from Natural Questions")
    
    # Combine all pairs
    all_pairs = []
    for name, data in datasets.items():
        all_pairs.extend(data)
    
    print(f"\nTotal pairs before deduplication: {len(all_pairs):,}")
    
    # Deduplicate
    unique_pairs = deduplicate(all_pairs)
    
    # Final shuffle
    random.shuffle(unique_pairs)
    
    # Save final dataset
    output_file = f"{TARGET_SIZE//1000}k_qa_dataset.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(unique_pairs[:TARGET_SIZE], f, indent=2, ensure_ascii=False)
    
    print(f"\nFinal dataset size: {len(unique_pairs):,}")
    print(f"Saved to {output_file}")
    
    return unique_pairs

if __name__ == "__main__":
    start_time = time.time()
    final_dataset = build_dataset()
    elapsed = time.time() - start_time
    print(f"\nTotal processing time: {elapsed//3600:.0f}h {(elapsed%3600)//60:.0f}m {elapsed%60:.0f}s")