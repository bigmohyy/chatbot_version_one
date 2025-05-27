import json
from ner_model_new import predict_with_two_models
from ner_model_py import predict_tags
from preprocessing_py import process_text_with_bio

def compare_models(num_questions=100):
    # Load the questions
    with open("processed_questions.json", "r") as f:
        questions = json.load(f)[:num_questions]
    
    # Initialize counters
    new_model_correct = 0
    old_model_correct = 0
    same_result = 0
    
    # Load models (assuming they've been trained and saved)
    # For the new model (dual model approach)
    pharaoh_model_path = "best_pharaoh_model.pt"
    entity_model_path = "best_entity_model.pt"
    
    # For the old model (single model)
    old_model_path = "best_bilstm_crf_model.pt"
    # Note: You'll need to load the old model's word2idx, idx2tag, and max_len
    # These would need to be saved or accessible
    
    for i, question in enumerate(questions):
        print(f"\nProcessing question {i+1}/{num_questions}: {question['text']}")
        
        # Preprocess the question
        processed = process_text_with_bio(question)
        non_stop_lemmas = processed["non_stop_lemmas"]
        true_tags = processed["non_stop_bio_tags"]
        
        # Get predictions from new model
        new_preds = predict_with_two_models(pharaoh_model_path, entity_model_path, non_stop_lemmas)
        new_pred_tags = [tag for (_, tag) in new_preds]
        
        # Get predictions from old model
        # NOTE: You'll need to load the old model's parameters (word2idx, idx2tag, max_len)
        # This is a placeholder - you'll need to implement this part
        
        old_preds = predict_tags(old_model, non_stop_lemmas, old_word2idx, old_idx2tag, old_max_len)
        old_pred_tags = [tag for (_, tag) in old_preds]
        
        # Compare with true tags
        new_correct = sum(1 for p, t in zip(new_pred_tags, true_tags) if p == t)
        old_correct = sum(1 for p, t in zip(old_pred_tags, true_tags) if p == t)
        
        if new_correct > old_correct:
            new_model_correct += 1
            print("New model performed better")
        elif old_correct > new_correct:
            old_model_correct += 1
            print("Old model performed better")
        else:
            same_result += 1
            print("Both models performed equally")
        
        print(f"True tags: {true_tags}")
        print(f"New model: {new_pred_tags}")
        print(f"Old model: {old_pred_tags}")
    
    print("\nFinal Results:")
    print(f"New model performed better: {new_model_correct} times")
    print(f"Old model performed better: {old_model_correct} times")
    print(f"Both models performed equally: {same_result} times")
    
    if new_model_correct > old_model_correct:
        print("Overall winner: New model")
    elif old_model_correct > new_model_correct:
        print("Overall winner: Old model")
    else:
        print("Both models performed equally overall")

# You'll need to add code to load the old model's parameters before calling this
# compare_models()