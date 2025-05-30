import json
from rank_bm25 import BM25Okapi
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from preprocessing_py import process_text_with_bio, process_new_question
from ner_model_new import BiLSTM_CRF,predict_with_two_models
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from nltk.corpus import wordnet
from sentence_transformers import util

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



with open("./final_data/preprocessed_knowledge_base_final.json", "r") as f:
    knowledge_base = json.load(f)

documents = []
metadata = []
kb_dictionary = set()
kb_word_embeddings = {}

# Initialize SentenceTransformer for embedding dictionary words
sentence_model = SentenceTransformer('all-MiniLM-L6-v2')

for pharaoh, sections in knowledge_base.items():
    for section, entries in sections.items():
        for entry in entries:
            doc = entry["non_stop_lemmas"] if isinstance(entry, dict) else entry.split()
            documents.append(doc)
            metadata.append({
                "pharaoh": pharaoh,
                "section": section,
                "original_text": entry["original_text"] if isinstance(entry, dict) else entry
            })
            # Add words to kb_dictionary
            for word in doc:
                kb_dictionary.add(word.lower())
            # Compute embeddings for unique words
            for word in set(doc):
                word_lower = word.lower()
                if word_lower not in kb_word_embeddings:
                    kb_word_embeddings[word_lower] = sentence_model.encode(word_lower, convert_to_numpy=True)

bm25 = BM25Okapi(documents)

# Debug: Print dictionary size
print(f"Knowledge Base Dictionary Size: {len(kb_dictionary)} words")
print(f"Sample Words: {list(kb_dictionary)[:10]}")

def get_pharaoh_from_query(query):
    """
    Extract pharaoh from labeled entities (tuple format), labeled strings, or raw NER query.
    """
    # Handle tuple format [(entity, entity_type), ...]
    if query and isinstance(query[0], tuple):
        for entity, entity_type in query:
            if entity_type == "PHARAOH":
                if entity.title() in {"seti","Seti", "ahmose","Ahmose","amenemhat","Amenemhat","senusret","Senusret","ramses","Ramses","ramesses","Ramesses"}:
                     return entity.title()+" i"
                else:
                    return entity.title()
                
    # Handle labeled strings (e.g., ['pharaoh:djoser'])
    if isinstance(query, list) and all(isinstance(q, str) for q in query):
        for entity in query:
            if entity.startswith("pharaoh:"):
                return entity.split(":", 1)[1].title()
            
    # Handle raw NER tuples (e.g., [('Djoser', 'B-PHARAOH')])
    pharaoh_tokens = []
    for token, tag in query:
        if tag == "B-PHARAOH":
            pharaoh_tokens = [token]
        elif tag == "I-PHARAOH" and pharaoh_tokens:
            pharaoh_tokens.append(token)

    if pharaoh_tokens and len(pharaoh_tokens) == 1:
        if pharaoh_tokens[0].lower() in {"seti","Seti", "ahmose","amenemhat","senusret","ramses","ramesses"}:
            pharaoh_tokens[0] += " i"

    return " ".join(pharaoh_tokens).title() if pharaoh_tokens else None


def convert_ner_to_labeled_query(ner_output):
    """
    Convert NER output to a list of tuples with combined entities and their types.
    e.g., [('co', 'B-CONTRADICTIONS'), ('-', 'I-CONTRADICTIONS'), ('regency', 'I-CONTRADICTIONS')]
    → [('co-regency', 'CONTRADICTIONS')]
    
    Args:
        ner_output: List of tuples [(token, tag), ...] from NER model.
    
    Returns:
        List of tuples [(entity, entity_type), ...].
    """
    labeled_entities = []
    i = 0
    while i < len(ner_output):
        token, tag = ner_output[i]
        if tag.startswith("B-"):
            entity_type = tag.split('-')[-1].upper()  # e.g., 'B-CONTRADICTIONS' → 'CONTRADICTIONS'
            entity_tokens = [token.lower()]
            # Collect subsequent I- tags of the same type
            j = i + 1
            while j < len(ner_output):
                next_token, next_tag = ner_output[j]
                if next_tag == f"I-{tag.split('-')[-1]}":
                    entity_tokens.append(next_token.lower())
                    j += 1
                else:
                    break
            # Combine tokens
            if '-' in entity_tokens:
                # Handle hyphenated terms like 'co-regency'
                entity = ''.join(entity_tokens)
            else:
                # Join with spaces for terms like '12th dynasty'
                entity = ' '.join(entity_tokens)
            labeled_entities.append((entity, entity_type))
            i = j
        else:
            i += 1
    return labeled_entities


def map_synonym_to_dictionary(word, kb_dictionary, kb_word_embeddings, sentence_model):
    """
    Map a word to the closest word in the knowledge base dictionary using WordNet synonyms.
    
    Args:
        word (str): Query word to map.
        kb_dictionary (set): Set of words from knowledge base.
        kb_word_embeddings (dict): Dictionary of {word: embedding} for knowledge base words.
        sentence_model (SentenceTransformer): Model to compute embeddings.
    
    Returns:
        str: Closest word in kb_dictionary or original word if no match.
    """
    word = word.lower()
    
    # If word is in dictionary, return it
    if word in kb_dictionary:
        return word
    
    # Get WordNet synonyms
    synonyms = set()
    for synset in wordnet.synsets(word):
        for lemma in synset.lemmas():
            synonym = lemma.name().lower().replace('_', ' ')
            synonyms.add(synonym)
    
    if not synonyms:
        return word  # No synonyms found, return original
    
    # Compute embedding for synonyms
    synonym_embeddings = sentence_model.encode(list(synonyms), convert_to_numpy=True)
    
    # Find closest dictionary word
    max_similarity = -1
    closest_word = word
    for dict_word, dict_embedding in kb_word_embeddings.items():
        for syn_embedding in synonym_embeddings:
            similarity = util.cos_sim(syn_embedding, dict_embedding).item()
            if similarity > max_similarity:
                max_similarity = similarity
                closest_word = dict_word
    
    # Only replace if similarity is high enough
    return closest_word if max_similarity > 0.5 else word


def expand_query(tokens, kb_dictionary, kb_word_embeddings, sentence_model):
    """
    Expand query by mapping out-of-vocabulary words to knowledge base words.
    
    Args:
        tokens (list): Query tokens to expand.
        kb_dictionary (set): Set of knowledge base words.
        kb_word_embeddings (dict): Dictionary of {word: embedding} for knowledge base words.
        sentence_model (SentenceTransformer): Model to compute embeddings.
    
    Returns:
        list: Expanded list of tokens.
    """
    expanded = []
    print("input to expand query",tokens)
    for token in tokens:
        token_lower = token.lower()
      
        mapped_token = map_synonym_to_dictionary(token_lower, kb_dictionary, kb_word_embeddings, sentence_model)
        expanded.append(mapped_token)
        # Add domain-specific synonyms for key terms
        domain_synonyms = {
            "campaign": ["expedition", "military operation"],
            "region": ["territory", "area", "land"],
            "wife": ["spouse", "queen"],
            "parent": ["father", "mother"],
            "dynasty": ["family", "lineage"],
            "battle": ["conflict", "war"],
            "temple": ["shrine", "monument"],
            "build":["construct","develop"],
            "die":["died"],
            "succeed":["successor"],
            "precede":["predecessor"],

            
        }
        if mapped_token in domain_synonyms:
            expanded.extend(domain_synonyms[mapped_token])
    
    return list(set(expanded))

def retrieve_bm25_approach1(question_tokens, query, kb_dictionary, kb_word_embeddings, sentence_model, top_k=10):
    # Map entity types to knowledge base sections
    section_mapping = {
        "MILITARY_CAMPAIGNS": "military_campaigns",
        "PERSONAL_DETAILS": "personal_details",
        "ADMINISTRATION_AND_GOVERNANCE": "administration_and_governance",
        "ECONOMIC_POLICIES": "economic_policies",
        "SOCIAL_REFORMS": "social_reforms",
        "ARCHITECTURAL_ACHIEVEMENTS": "architectural_achievements",
        "RELIGIOUS_PRACTICES": "religious_practices",
        "ADMINISTRATION_AND_GOVERNANCE":"administration_and_governance",
        "LEGACY": "legacy",
        "DEATH": "death",
        "CONTRADICTIONS": "contradictions"
    }
    
    # Extract entities and section from labeled query



    labeled_query = convert_ner_to_labeled_query(query)
    print("labeled query",labeled_query)
    entities = []
    section_filter = []
    for entity, entity_type in labeled_query:
        if entity_type == "PHARAOH":
            if get_pharaoh_from_query(labeled_query)!= None:
                entities.append(entity.lower())
                entities.append(entity.lower()) # Double-weight pharaoh
        else:
            entities.append(entity.lower())
        if entity_type in section_mapping:
            print("section mapping",entity_type,section_mapping[entity_type])
            section_filter.append(section_mapping[entity_type])

    print("Ana hena gowa bm25")
    print(f"Entities: {entities}")
    print(f"Section Filter: {section_filter}\n")

    # pharaoh_name=0
    # for token in query:
    #     text,tag   =token
    #     if tag=="B-PHARAOH":
    #         pharaoh_name = text.lower()
    #         break

    # suffixes = { 'ii', 'iii','iv','II','III','IV'}
    # cleaned_question_tokens = []
    # skip_next = False
    # for idx, token in enumerate(question_tokens):
    #     if skip_next:
    #         skip_next = False
    #         continue
    #     token_lower = token.lower()
    #     if token_lower==pharaoh_name:
    #         if idx + 1 < len(question_tokens):
    #             next_token = question_tokens[idx + 1].lower()
    #             if next_token in suffixes:
    #                 skip_next = True  
    #         continue
    #     if token.isalnum():
    #         cleaned_question_tokens.append(token)
    
    cleaned_question_tokens = [token for token in question_tokens if token.isalnum()]
    print("cleaned question tokens",cleaned_question_tokens)
    print("entites",entities)
    combined_query = entities+[word for word in cleaned_question_tokens if word not in entities]
    print("reem",combined_query)
    combined_query = expand_query(combined_query, kb_dictionary, kb_word_embeddings, sentence_model)
    print("Ana hena gowa bm25 #2")
    print(f"Combined Query: {combined_query}\n")
    
    pharaoh = get_pharaoh_from_query(labeled_query)
    if pharaoh:
        pharaoh=pharaoh.lower()
        if pharaoh =="ramesse ii":
            pharaoh= "ramesses ii"
    print("Detected Pharaoh:", pharaoh)
    
    if "ramesse ii" in combined_query:
        for i, token in enumerate(combined_query):
            if token.lower() == "ramesse ii":
                combined_query[i] = "ramesses ii"
            if token.lower() == "ramesse":
                combined_query[i] = "ramesses"
    
    print("Combined Query after pharaoh replacement:", combined_query)

    if pharaoh and pharaoh in knowledge_base:
        print("la2to f knowledge base",pharaoh)
        filtered_docs = []
        filtered_meta = []
        filtered_indices = []
        for i, meta in enumerate(metadata):
            if meta["pharaoh"].lower().replace(" ", "") == pharaoh.lower().replace(" ", ""):
                if section_filter and meta["section"] not in section_filter:
                    # print("sectionss",meta["section"])
                    continue
                filtered_docs.append(documents[i])
                filtered_meta.append(meta)
                filtered_indices.append(i)
        # print(f"Filtered Documents ({len(filtered_docs)}):")
        # for doc, meta in zip(filtered_docs, filtered_meta):
        #     print(f"Doc: {doc}, Text: {meta['original_text']}")
        
        if not filtered_docs:
            print(f"No documents found for pharaoh: {pharaoh} in section: {section_filter}")
            scores = bm25.get_scores(combined_query)
            print("BM25 Scores (fallback):", scores)
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
            results = []
            for idx in top_indices:
                results.append({
                    "score": scores[idx],
                    "metadata": metadata[idx],
                    "text": metadata[idx]["original_text"],
                    "global_index": idx
                })
            return results
        
        temp_bm25 = BM25Okapi(filtered_docs)
        scores = temp_bm25.get_scores(combined_query)
        print("BM25 Scores:", scores)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for idx in top_indices:
            results.append({
                "score": scores[idx],
                "metadata": filtered_meta[idx],
                "text": filtered_meta[idx]["original_text"],
                "global_index": filtered_indices[idx]
            })
            print("results from bm25", filtered_meta[idx]["original_text"],scores[idx])
        return results
    else:
        print("No pharaoh detected, using full BM25 search")
        scores = bm25.get_scores(combined_query)
        print("BM25 Scores:", scores)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for idx in top_indices:
            results.append({
                "score": scores[idx],
                "metadata": metadata[idx],
                "text": metadata[idx]["original_text"],
                "global_index": idx
            })
        return results
    

sentences = [entry["original_text"] if isinstance(entry, dict) else entry for _, sections in knowledge_base.items() for section, entries in sections.items() for entry in entries]
embeddings = sentence_model.encode(sentences, convert_to_numpy=True)
embedding_dim = embeddings.shape[1]
index = faiss.IndexFlatL2(embedding_dim)
index.add(embeddings)

def retrieve_faiss(question_tokens,question, query, top_k=5, candidate_metadata=None):
    entities = []
    pharaoh_tokens = []
    for token, tag in query:
        if tag == "B-PHARAOH" or tag == "I-PHARAOH":
            pharaoh_tokens.append(token.lower())
            entities.append(token.lower())
        elif tag.startswith("B-"):
            entities.append(token.lower())

    if pharaoh_tokens and len(pharaoh_tokens) == 1:
        if pharaoh_tokens[0].lower() in {"seti", "ahmose","amenemhat","senusret","ramses","ramesses"}:
            pharaoh_tokens[0] += " i"

    if pharaoh_tokens:
        entities.append(" ".join(pharaoh_tokens))  # Add full pharaoh name
    print("Ana hena gowa faiss")
    print(f": {entities}\n")
    
    # enhanced_query = question + " " + " ".join(entities)
    enhanced_query = question_tokens
    print("Ana hena gowa faiss #2")
    print(enhanced_query)
    
    query_embedding = sentence_model.encode([enhanced_query], convert_to_numpy=True)
    
    if candidate_metadata is None:
        distances, indices = index.search(query_embedding, top_k)
        results = []
        for i, idx in enumerate(indices[0]):
            results.append({
                "distance": distances[0][i],
                "metadata": metadata[idx],
                "text": metadata[idx]["original_text"],
                "index": idx
            })
    else:
        candidate_sentences = [meta["original_text"] for meta in candidate_metadata]
        candidate_embeddings = sentence_model.encode(candidate_sentences, convert_to_numpy=True)
        temp_index = faiss.IndexFlatL2(embedding_dim)
        temp_index.add(candidate_embeddings)
        distances, indices = temp_index.search(query_embedding, min(top_k, len(candidate_metadata)))
        results = []
        for i, idx in enumerate(indices[0]):
            results.append({
                "distance": distances[0][i],
                "metadata": candidate_metadata[idx],
                "text": candidate_metadata[idx]["original_text"],
                "index": idx
            })
    
    return results

def retrieve_hybrid_approach1(question, question_tokens, query, kb_dictionary, kb_word_embeddings, sentence_model, top_k=5, bm25_threshold=0.1, bm25_weight=0.7, faiss_weight=0.3):

    bm25_results = retrieve_bm25_approach1(question_tokens, query, kb_dictionary, kb_word_embeddings, sentence_model, top_k=10)
    
    if not bm25_results or all(res["score"] <= 0 for res in bm25_results):
        print("No valid BM25 candidates, using FAISS")
        faiss_results = retrieve_faiss(question_tokens,question, query, top_k=top_k, candidate_metadata=None)
        results = [{
            "combined_score": faiss_weight * (1 - (res["distance"] / (res["distance"] + 1))),
            "bm25_score": 0.0,
            "faiss_distance": res["distance"],
            "metadata": res["metadata"],
            "text": res["text"]
        } for res in faiss_results]
        return results
    
    bm25_candidates = [(i, res["score"]) for i, res in enumerate(bm25_results) if res["score"] > bm25_threshold]
    bm25_indices = [i for i, score in sorted(bm25_candidates, key=lambda x: x[1], reverse=True)]
    
    if not bm25_indices:
        print(f"No BM25 candidates above threshold {bm25_threshold}, using BM25 only")
        results = []
        max_bm25 = max(res["score"] for res in bm25_results if res["score"] > 0) if any(res["score"] > 0 for res in bm25_results) else 1
        for res in bm25_results[:top_k]:
            bm25_norm = res["score"] / max_bm25 if res["score"] > 0 else 0.0
            results.append({
                "combined_score": bm25_weight * bm25_norm,
                "bm25_score": res["score"],
                "faiss_distance": None,
                "metadata": res["metadata"],
                "text": res["text"]
            })
        return results
    
    candidate_metadata = [bm25_results[i]["metadata"] for i in bm25_indices]
    print("Candidate Metadata:", candidate_metadata)
    faiss_results = retrieve_faiss(question_tokens,question, query, top_k=min(top_k, len(candidate_metadata)), candidate_metadata=candidate_metadata)
    print("FAISS Results:", faiss_results)
    results = []
    max_bm25 = max(res["score"] for res in bm25_results if res["score"] > 0) if any(res["score"] > 0 for res in bm25_results) else 1
    for faiss_res in faiss_results:
        faiss_idx = faiss_res["index"]
        orig_idx = bm25_indices[faiss_idx]
        bm25_score = bm25_results[orig_idx]["score"]
        bm25_norm = bm25_score / max_bm25 if bm25_score > 0 else 0.0
        print("bm25 score",bm25_score, bm25_norm )
        faiss_norm = 1 - (faiss_res["distance"] / (faiss_res["distance"] + 1))
        print("faiss norm",faiss_norm)
        section_bonus = 0.1 if faiss_res["metadata"]["section"] == "military_campaigns" else 0.0
        combined_score = bm25_weight * bm25_norm + faiss_weight * faiss_norm + section_bonus
        # combined_score=bm25_weight*bm25_norm
        results.append({
            "combined_score": combined_score,
            "bm25_score": bm25_score,
            "faiss_distance": faiss_res["distance"],
            "metadata": faiss_res["metadata"],
            "text": faiss_res["text"]
        })
    
    results.sort(key=lambda x: x["combined_score"], reverse=True)
    return results[:top_k]

def process_new_question_with_ner(question):
    question_tokens_dict = process_new_question(question)
    print("Question Tokens Dict:", question_tokens_dict)
    question_tokens = question_tokens_dict["non_stop_lemmas"]
    # Clean question_tokens to remove non-alphanumeric tokens
    cleaned_question_tokens = [token for token in question_tokens if token.isalnum()]
    print("Question Tokens:", question_tokens)
    print("Cleaned Question Tokens:", cleaned_question_tokens)
    query=[]
    if not cleaned_question_tokens:
        print("No valid tokens after cleaning. Returning empty results.")
    else:
        query =  predict_with_two_models("./final_data/best_pharaoh_model_final.pt","./final_data/best_entity_model_final.pt",cleaned_question_tokens)
        print("NER Output:", query)
        labeled_query = convert_ner_to_labeled_query(query)
        print("Labeled Query:", labeled_query)
    return query,cleaned_question_tokens




import json
import traceback
from collections import Counter

# Assume these are globally available or imported
# from preprocessing_py import process_new_question
# from ner_model_py import predict_tags
# from your_retrieval_module import retrieve_hybrid_approach1, convert_ner_to_labeled_query, get_pharaoh_from_query, retrieve_bm25_approach1, retrieve_faiss

def convert_to_serializable(obj):
    """
    Convert numpy types and other non-serializable objects to JSON-serializable types.
    """
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_serializable(item) for item in obj)
    elif obj is None:
        return None
    else:
        return obj

def save_retrieval_results(dataset_path, output_path):
    """
    Process questions from dataset and save retrieval results to JSON file.
    
    Args:
        dataset_path (str): Path to the preprocessed dataset JSON file
        output_path (str): Path where results will be saved
    """
    # Load preprocessed dataset
    try:
        with open(dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        print(f"Successfully loaded dataset with {len(dataset)} questions")
    except FileNotFoundError:
        print(f"Error: Dataset file '{dataset_path}' not found")
        return
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in dataset file - {e}")
        return
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
    
    # Validate dataset structure
    if not isinstance(dataset, list) or not dataset:
        print("Error: Dataset should be a non-empty list")
        return
    
    # Initialize counters and output list
    total_questions = len(dataset)
    successful = 0
    errors = []
    error_types = Counter()
    output_data = []
    
    print(f"Processing {total_questions} questions from {dataset_path}\n")
    print("=" * 80)
    
    # Iterate through each question
    for idx, entry in enumerate(dataset, 1):
        # Handle different possible entry formats
        if isinstance(entry, dict):
            original_question = entry.get('original', entry.get('question', ''))
        elif isinstance(entry, str):
            original_question = entry
        else:
            original_question = str(entry)
        
        if not original_question.strip():
            print(f"[{idx}/{total_questions}] Skipping empty question")
            continue
            
        print(f"[{idx}/{total_questions}] Processing: {original_question[:100]}{'...' if len(original_question) > 100 else ''}")
        
        result_entry = {
            "question_id": idx,
            "question": original_question,
            "tokens": [],
            "ner_output": [],
            "labeled_query": [],
            "retrieval_results": [],
            "status": "pending",
            "error_message": None,
            "processing_time": None
        }
        
        try:
            import time
            start_time = time.time()
            
            # Process question tokens
            print(f"  Step 1: Processing question tokens...")
            question_tokens_dict = process_new_question(original_question)
            question_tokens = question_tokens_dict.get("non_stop_lemmas", [])
            cleaned_question_tokens = [token for token in question_tokens if token.isalnum()]
            
            result_entry["tokens"] = cleaned_question_tokens
            print(f"    Tokens: {len(cleaned_question_tokens)} valid tokens")
            
            # Check for empty tokens
            if not cleaned_question_tokens:
                raise ValueError("No valid alphanumeric tokens found after preprocessing")
            
            # Get NER tags
            print(f"  Step 2: Running NER model...")
            query = predict_with_two_models("./final_data/best_pharaoh_model_final.pt", "./final_data/best_entity_model_final.pt", cleaned_question_tokens)
            
            # Convert NER output to serializable format
            ner_output_serializable = [[str(token), str(tag)] for token, tag in query]
            result_entry["ner_output"] = ner_output_serializable
            print(f"    NER entities found: {len([tag for token, tag in query if not tag.startswith('O')])}")
            
            # Convert to labeled query
            print(f"  Step 3: Converting to labeled query...")
            labeled_query = convert_ner_to_labeled_query(query)
            labeled_query_serializable = [[str(entity), str(label)] for entity, label in labeled_query]
            result_entry["labeled_query"] = labeled_query_serializable
            print(f"    Labeled entities: {len(labeled_query_serializable)}")
            
            # Retrieve results using hybrid approach
            print(f"  Step 4: Retrieving relevant documents...")
            hybrid_results = retrieve_hybrid_approach1(
                question=original_question,
                question_tokens=cleaned_question_tokens,
                query=query,
                kb_dictionary=kb_dictionary,
                kb_word_embeddings=kb_word_embeddings,
                sentence_model=sentence_model,
                top_k=3,
                bm25_threshold=0.1,
                bm25_weight=0.7,
                faiss_weight=0.3
            )
            
            # Convert results to serializable format
            serializable_results = []
            for result in hybrid_results:
                result_dict = {
                    "combined_score": convert_to_serializable(result.get("combined_score", 0.0)),
                    "bm25_score": convert_to_serializable(result.get("bm25_score", 0.0)),
                    "faiss_distance": convert_to_serializable(result.get("faiss_distance")),
                    "pharaoh": str(result["metadata"]["pharaoh"]) if result.get("metadata") else "",
                    "section": str(result["metadata"]["section"]) if result.get("metadata") else "",
                    "text": str(result.get("text", ""))
                }
                serializable_results.append(result_dict)
            
            result_entry["retrieval_results"] = serializable_results
            result_entry["status"] = "success"
            result_entry["processing_time"] = round(time.time() - start_time, 4)
            
            print(f"    Retrieved: {len(serializable_results)} documents")
            print(f"  ✓ Success in {result_entry['processing_time']}s")
            successful += 1
            
        except Exception as e:
            error_message = str(e)
            result_entry["status"] = "error"
            result_entry["error_message"] = error_message
            result_entry["processing_time"] = round(time.time() - start_time, 4) if 'start_time' in locals() else None
            
            errors.append((original_question, error_message))
            error_types[type(e).__name__] += 1
            
            print(f"  ✗ Error: {error_message}")
            if len(error_message) > 100:
                print(f"    Full traceback:")
                traceback.print_exc()
        
        # Add to output data
        output_data.append(result_entry)
        print()  # Empty line for readability
    
    # Save results to JSON with proper error handling
    print("=" * 80)
    print("Saving results...")
    
    try:
        # Create summary statistics
        summary = {
            "total_questions": total_questions,
            "successful": successful,
            "failed": len(errors),
            "success_rate": round(successful / total_questions * 100, 2) if total_questions > 0 else 0,
            "error_types": dict(error_types),
            "processing_timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Final output structure
        final_output = {
            "summary": summary,
            "results": output_data
        }
        
        # Convert everything to be JSON serializable
        final_output = convert_to_serializable(final_output)
        
        # Save with proper encoding and formatting
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_output, f, indent=2, ensure_ascii=False, separators=(',', ': '))
        
        print(f"✓ Results successfully saved to '{output_path}'")
        
    except Exception as e:
        backup_path = output_path.replace('.json', '_backup.json')
        print(f"✗ Error saving to '{output_path}': {e}")
        
        try:
            # Try to save a simplified version
            simplified_output = {
                "summary": summary,
                "error_message": f"Full results could not be saved due to: {str(e)}",
                "partial_results": output_data[:10]  # Save first 10 results
            }
            simplified_output = convert_to_serializable(simplified_output)
            
            with open(backup_path, 'w', encoding='utf-8') as f:
                json.dump(simplified_output, f, indent=2, ensure_ascii=False)
            print(f"✓ Partial results saved to '{backup_path}'")
        except Exception as e2:
            print(f"✗ Could not save backup either: {e2}")
    
    # Print final summary
    print("\n" + "=" * 80)
    print("PROCESSING SUMMARY")
    print("=" * 80)
    print(f"Total Questions Processed: {total_questions}")
    print(f"Successful: {successful} ({successful/total_questions*100:.1f}%)")
    print(f"Failed: {len(errors)} ({len(errors)/total_questions*100:.1f}%)")
    
    if error_types:
        print(f"\nError Breakdown:")
        for error_type, count in error_types.most_common():
            print(f"  {error_type}: {count} ({count/len(errors)*100:.1f}%)")
    
    if errors and len(errors) <= 5:  # Show details for few errors
        print(f"\nFailed Questions:")
        for i, (question, error) in enumerate(errors, 1):
            print(f"  {i}. {question[:100]}{'...' if len(question) > 100 else ''}")
            print(f"     Error: {error}")
    elif errors:
        print(f"\nFirst 3 Failed Questions:")
        for i, (question, error) in enumerate(errors[:3], 1):
            print(f"  {i}. {question[:100]}{'...' if len(question) > 100 else ''}")
            print(f"     Error: {error}")
        print(f"  ... and {len(errors) - 3} more")
    
    print("=" * 80)
    return successful, len(errors), output_path

# Run the test
if __name__ == "__main__":
    dataset_path = "./final_data/processed_questions_final.json"
    output_path = "./final_data/retrieval_results_final.json"
    save_retrieval_results(dataset_path, output_path)