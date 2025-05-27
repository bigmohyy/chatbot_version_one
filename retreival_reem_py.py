import json
from rank_bm25 import BM25Okapi
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from preprocessing_py import process_text_with_bio, process_new_question
from ner_model_new import BiLSTM_CRF, predict_with_two_models
from sentence_transformers import util
import time
import traceback
from collections import Counter


def convert_to_serializable(obj):
    """Convert numpy/torch objects to JSON serializable format"""
    if isinstance(obj, (np.ndarray, torch.Tensor)):
        return obj.tolist()
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_serializable(item) for item in obj)
    else:
        return obj


def convert_ner_to_labeled_query(ner_output):
    """Convert NER output to labeled query format"""
    labeled_query = []
    current_entity = []
    current_label = None
    
    for token, tag in ner_output:
        if tag.startswith('B-'):
            # Start of new entity
            if current_entity and current_label:
                labeled_query.append([' '.join(current_entity), current_label])
            current_entity = [token]
            current_label = tag[2:]  # Remove 'B-' prefix
        elif tag.startswith('I-') and current_label == tag[2:]:
            # Continuation of current entity
            current_entity.append(token)
        else:
            # End of entity or O tag
            if current_entity and current_label:
                labeled_query.append([' '.join(current_entity), current_label])
            current_entity = []
            current_label = None
    
    # Handle last entity
    if current_entity and current_label:
        labeled_query.append([' '.join(current_entity), current_label])
    
    return labeled_query


class EnhancedRetrieval:
    def __init__(self, knowledge_base_path, qa_pairs_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Load knowledge base
        with open(knowledge_base_path, "r") as f:
            self.knowledge_base = json.load(f)
            
        # Load Q&A pairs
        with open(qa_pairs_path, "r") as f:
            self.qa_pairs = json.load(f)
        
        self.documents = []
        self.metadata = []
        self.kb_dictionary = set()
        self.kb_word_embeddings = {}
        
        self._process_knowledge_base()
        self._process_qa_pairs()
        self._build_indices()
    
    def _process_knowledge_base(self):
        """Process original knowledge base entries"""
        for pharaoh, sections in self.knowledge_base.items():
            for section, entries in sections.items():
                for entry in entries:
                    doc = entry["non_stop_lemmas"] if isinstance(entry, dict) else entry.split()
                    self.documents.append(doc)
                    self.metadata.append({
                        "pharaoh": pharaoh,
                        "section": section,
                        "original_text": entry["original_text"] if isinstance(entry, dict) else entry,
                        "source_type": "knowledge_base",
                        "content_type": "passage"
                    })
                    
                    # Add words to dictionary and embeddings
                    for word in doc:
                        self.kb_dictionary.add(word.lower())
                    for word in set(doc):
                        word_lower = word.lower()
                        if word_lower not in self.kb_word_embeddings:
                            self.kb_word_embeddings[word_lower] = self.sentence_model.encode(
                                word_lower, convert_to_numpy=True
                            )
    
    def _process_qa_pairs(self):
        """Process Q&A pairs and add them to the retrieval corpus"""
        for qa_pair in self.qa_pairs:
            question = qa_pair.get("question", "")
            answer = qa_pair.get("answer", "")
            
            if not question or not answer:
                continue
                
            # Extract entities from question to determine pharaoh and section
            pharaoh, section = self._extract_pharaoh_and_section_from_qa(question)
            
            # Process question tokens
            question_processed = process_new_question(question)
            question_tokens = question_processed.get("non_stop_lemmas", question.split())
            
            # Process answer tokens  
            answer_processed = process_new_question(answer)
            answer_tokens = answer_processed.get("non_stop_lemmas", answer.split())
            
            # Combine question and answer tokens for better retrieval
            combined_tokens = question_tokens + answer_tokens
             
            # Add answer as a document
            self.documents.append(answer_tokens)
            self.metadata.append({
                "pharaoh": pharaoh,
                "section": section,
                "original_text": answer,
                "source_type": "qa_answer", 
                "content_type": "answer",
                "paired_question": question,
                "qa_id": len([m for m in self.metadata if m.get("source_type") == "qa_answer"])
            })
            
            # Update dictionary and embeddings
            for word in combined_tokens:
                self.kb_dictionary.add(word.lower())
            for word in set(combined_tokens):
                word_lower = word.lower()
                if word_lower not in self.kb_word_embeddings:
                    self.kb_word_embeddings[word_lower] = self.sentence_model.encode(
                        word_lower, convert_to_numpy=True
                    )
    
    def _extract_pharaoh_and_section_from_qa(self, text):
        """Extract pharaoh and section information from Q&A text using NER"""
        try:
            # Process text to get tokens
            processed = process_new_question(text)
            tokens = [token for token in processed.get("non_stop_lemmas", []) if token.isalnum()]
            
            if not tokens:
                return "Unknown", "general"
            
            # Use NER to extract entities
            ner_output = predict_with_two_models("best_pharaoh_model.pt", "best_entity_model.pt", tokens)
            
            # Extract pharaoh
            pharaoh_tokens = []
            for token, tag in ner_output:
                if tag == "B-PHARAOH":
                    pharaoh_tokens = [token]
                elif tag == "I-PHARAOH" and pharaoh_tokens:
                    pharaoh_tokens.append(token)
            
            pharaoh = " ".join(pharaoh_tokens).title() if pharaoh_tokens else "Unknown"
            
            # Map entity types to sections
            section_mapping = {
                "MILITARY_CAMPAIGNS": "military_campaigns",
                "PERSONAL_DETAILS": "personal_details", 
                "ADMINISTRATION_AND_GOVERNANCE": "administration_and_governance",
                "ECONOMIC_POLICIES": "economic_policies",
                "SOCIAL_REFORMS": "social_reforms",
                "ARCHITECTURAL_ACHIEVEMENTS": "architectural_achievements",
                "RELIGIOUS_PRACTICES": "religious_practices",
                "LEGACY": "legacy",
                "DEATH": "death",
                "CONTRADICTIONS": "contradictions"
            }
            
            # Extract section
            section = "general"  # default
            for token, tag in ner_output:
                if tag.startswith("B-") and tag.split("-")[-1] in section_mapping:
                    section = section_mapping[tag.split("-")[-1]]
                    break
            
            return pharaoh, section
            
        except Exception as e:
            print(f"Error extracting pharaoh/section from: {text[:50]}... Error: {e}")
            return "Unknown", "general"
    
    def _build_indices(self):
        """Build BM25 and FAISS indices"""
        # Build BM25 index
        self.bm25 = BM25Okapi(self.documents)
        
        # Build FAISS index
        sentences = [meta["original_text"] for meta in self.metadata]
        embeddings = self.sentence_model.encode(sentences, convert_to_numpy=True)
        
        embedding_dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.index.add(embeddings)
        
        print(f"Built indices with {len(self.documents)} documents")
        print(f"Knowledge base entries: {len([m for m in self.metadata if m['source_type'] == 'knowledge_base'])}")
        print(f"Q&A entries: {len([m for m in self.metadata if m['source_type'].startswith('qa')])}")
    
    def retrieve_with_source_weighting(self, question, question_tokens, query, top_k=5, 
                                     kb_weight=1.0, qa_weight=0.8, answer_boost=1.0):
        """
        Enhanced retrieval with source type weighting
        
        Args:
            question: Original question text
            question_tokens: Processed question tokens
            query: NER output
            top_k: Number of results to return
            kb_weight: Weight for knowledge base results
            qa_weight: Weight for Q&A results  
            answer_boost: Extra boost for direct answers
        """
        
        # Get hybrid results using existing method but with expanded corpus
        results = self._get_hybrid_results(question, question_tokens, query, top_k * 2)
        
        # Apply source-based weighting and filtering
        weighted_results = []
        seen_texts = set()  # Avoid duplicates
        
        for result in results:
            source_type = result["metadata"]["source_type"]
            content_type = result["metadata"]["content_type"]
            
            # Apply source weighting
            if source_type == "knowledge_base":
                weight_multiplier = kb_weight
            elif content_type == "answer":
                weight_multiplier = answer_boost
            else:
                weight_multiplier = 1.0
            
            # Apply weighting
            weighted_score = result["combined_score"] * weight_multiplier
            
            # Check for duplicates (avoid showing same answer multiple times)
            text_key = result["text"].strip().lower()
            if text_key in seen_texts:
                continue
            seen_texts.add(text_key)
            
            weighted_results.append({
                **result,
                "weighted_score": weighted_score,
                "source_weight": weight_multiplier,
                "is_qa_derived": source_type.startswith("qa")
            })
        
        # Sort by weighted score and return top_k
        weighted_results.sort(key=lambda x: x["weighted_score"], reverse=True)
        return weighted_results[:top_k]
    
    def _get_hybrid_results(self, question, question_tokens, query, top_k):
        """Use existing hybrid retrieval method with expanded corpus"""
        # Get BM25 results
        combined_query = self._expand_query(question_tokens, query)
        bm25_scores = self.bm25.get_scores(combined_query)
        
        # Get top BM25 candidates
        bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k]
        
        # Get FAISS results for BM25 candidates
        candidate_metadata = [self.metadata[i] for i in bm25_indices]
        faiss_results = self._get_faiss_results(question, query, candidate_metadata, top_k)
        
        # Combine scores
        results = []
        max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1
        
        for faiss_res in faiss_results:
            faiss_idx = faiss_res["index"]
            orig_idx = bm25_indices[faiss_idx]
            
            bm25_score = bm25_scores[orig_idx]
            bm25_norm = bm25_score / max_bm25 if bm25_score > 0 else 0.0
            faiss_norm = 1 - (faiss_res["distance"] / (faiss_res["distance"] + 1))
            
            combined_score = 0.7 * bm25_norm + 0.3 * faiss_norm
            
            results.append({
                "combined_score": combined_score,
                "bm25_score": bm25_score,
                "faiss_distance": faiss_res["distance"],
                "metadata": faiss_res["metadata"],
                "text": faiss_res["text"]
            })
        
        return results
    
    def _expand_query(self, question_tokens, ner_query):
        """Expand query tokens (simplified version of your existing method)"""
        entities = []
        for token, tag in ner_query:
            if not tag.startswith('O'):
                entities.append(token.lower())
        
        return question_tokens + entities
    
    def _get_faiss_results(self, question, query, candidate_metadata, top_k):
        """Get FAISS results for given candidates"""
        if not candidate_metadata:
            return []
        
        # Enhanced query with entities
        entities = [token for token, tag in query if not tag.startswith('O')]
        enhanced_query = question + " " + " ".join(entities)
        
        query_embedding = self.sentence_model.encode([enhanced_query], convert_to_numpy=True)
        
        # Create temporary index for candidates
        candidate_sentences = [meta["original_text"] for meta in candidate_metadata]
        candidate_embeddings = self.sentence_model.encode(candidate_sentences, convert_to_numpy=True)
        
        temp_index = faiss.IndexFlatL2(candidate_embeddings.shape[1])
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

    def save_retrieval_results(self, dataset_path, output_path):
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
                query = predict_with_two_models("best_pharaoh_model.pt", "best_entity_model.pt", cleaned_question_tokens)
                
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
                
                # Retrieve results using enhanced retrieval with source weighting
                print(f"  Step 4: Retrieving relevant documents...")
                hybrid_results = self.retrieve_with_source_weighting(
                    question=original_question,
                    question_tokens=cleaned_question_tokens,
                    query=query,
                    top_k=3,
                    kb_weight=1.0,
                    qa_weight=0.9,
                    answer_boost=1.2
                )
                
                # Convert results to serializable format
                serializable_results = []
                for result in hybrid_results:
                    result_dict = {
                        "combined_score": convert_to_serializable(result.get("combined_score", 0.0)),
                        "weighted_score": convert_to_serializable(result.get("weighted_score", 0.0)),
                        "bm25_score": convert_to_serializable(result.get("bm25_score", 0.0)),
                        "faiss_distance": convert_to_serializable(result.get("faiss_distance")),
                        "source_weight": convert_to_serializable(result.get("source_weight", 1.0)),
                        "is_qa_derived": result.get("is_qa_derived", False),
                        "pharaoh": str(result["metadata"]["pharaoh"]) if result.get("metadata") else "",
                        "section": str(result["metadata"]["section"]) if result.get("metadata") else "",
                        "source_type": str(result["metadata"]["source_type"]) if result.get("metadata") else "",
                        "content_type": str(result["metadata"]["content_type"]) if result.get("metadata") else "",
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


def main():
    # Initialize enhanced retrieval system
    retrieval_system = EnhancedRetrieval(
        knowledge_base_path="preprocessed_knowledge_base.json",
        qa_pairs_path="questions_answers_sample.json"
    )
    
    # # Example 1: Test single question
    # print("=== SINGLE QUESTION TEST ===")
    # question = "Why is Teti considered a transitional figure in Egyptian history?"
    # question_tokens_dict = process_new_question(question)
    # question_tokens = question_tokens_dict["non_stop_lemmas"]
    # cleaned_question_tokens = [token for token in question_tokens if token.isalnum()]
    
    # if cleaned_question_tokens:
    #     # Get NER output
    #     query = predict_with_two_models("best_pharaoh_model.pt", "best_entity_model.pt", cleaned_question_tokens)
        
    #     # Retrieve with source weighting
    #     results = retrieval_system.retrieve_with_source_weighting(
    #         question=question,
    #         question_tokens=cleaned_question_tokens,
    #         query=query,
    #         top_k=5,
    #         kb_weight=1.0,      # Standard weight for knowledge base
    #         qa_weight=0.9,      # Slightly lower weight for Q&A
    #         answer_boost=1.2    # Boost for direct answers
    #     )
        
    #     # Display results
    #     print(f"Question: {question}\n")
    #     for i, result in enumerate(results, 1):
    #         print(f"Result {i}:")
    #         print(f"  Weighted Score: {result['weighted_score']:.4f}")
    #         print(f"  Source: {result['metadata']['source_type']} ({result['metadata']['content_type']})")
    #         print(f"  Pharaoh: {result['metadata']['pharaoh']}")
    #         print(f"  Section: {result['metadata']['section']}")
    #         print(f"  Text: {result['text'][:200]}...")
    #         if result['metadata']['source_type'].startswith('qa') and 'paired_question' in result['metadata']:
    #             print(f"  Paired Question: {result['metadata']['paired_question'][:100]}...")
    #         print()
    
    # Example 2: Batch process dataset
    print("\n=== BATCH PROCESSING ===")
    dataset_path = "processed_questions_sample.json"  # Your dataset file
    output_path = "enhanced_retrieval_results.json"
    
    # Process all questions and save results
    success_count, error_count, output_file = retrieval_system.save_retrieval_results(
        dataset_path=dataset_path,
        output_path=output_path
    )
    
    print(f"\nBatch processing completed!")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()