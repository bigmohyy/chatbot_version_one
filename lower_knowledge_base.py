import json

def lowercase_json(json_file_path):
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    def lower_all(obj):
        if isinstance(obj, dict):
            return {k.lower(): lower_all(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [lower_all(elem) for elem in obj]
        elif isinstance(obj, str):
            return obj.lower()
        else:
            return obj

    return lower_all(data)

lowercased_data = lowercase_json('preprocessed_knowledge_base.json')

# If you want to write it back to a file:
with open('preprocessed_knowledge_base_lower.json', 'w', encoding='utf-8') as f:
    json.dump(lowercased_data, f, ensure_ascii=False, indent=4)