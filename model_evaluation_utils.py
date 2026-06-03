from convert_labels_to_dnrti import CYNER_TO_DNRTI, SECUREBERT_TO_DNRTI, enhance_mapping

# Helper class for evaluation and conversion of entity spans and types across different schemas and formats
class Entity:
    def __init__(self, e_type, start, end):
        self.e_type = e_type
        self.start = start
        self.end = end

    def __repr__(self):
        return f"Entity({self.e_type}, {self.start}:{self.end})"


def tokens_to_text(tokens):
    """Rebuild a text string from tokenized input."""
    text = ""
    for token in tokens:
        if token in {".", ","}:
            text += token
        elif text:
            text += " " + token
        else:
            text += token
    return text


def consolidate_results(results):
    """Merge Hugging Face token-classification output into token/label pairs."""
    tokens = []
    labels = []
    last_end = -1
    last_token = None
    last_entity_group = None

    for result in results:
        if result["start"] == last_end and result["entity_group"] == last_entity_group:
            last_token += result["word"]
        else:
            if last_token is not None:
                tokens.append(last_token.strip())
                labels.append(last_entity_group)
            last_token = result["word"]
        last_end = result["end"]
        last_entity_group = result["entity_group"]

    if last_token is not None:
        tokens.append(last_token.strip())
        labels.append(last_entity_group)

    return tokens, labels

def hf_output_to_entities(hf_predictions):
    """Convert Hugging Face pipeline output into merged Entity objects."""
    if not hf_predictions:
        return []

    sorted_preds = sorted(hf_predictions, key=lambda x: x["start"])
    merged_entities = []
    current_type = sorted_preds[0]["entity_group"]
    current_start = sorted_preds[0]["start"]
    current_end = sorted_preds[0]["end"]

    for pred in sorted_preds[1:]:
        if pred["entity_group"] == current_type and pred["start"] <= current_end + 1:
            current_end = max(current_end, pred["end"])
        else:
            merged_entities.append(Entity(current_type, current_start, current_end))
            current_type = pred["entity_group"]
            current_start = pred["start"]
            current_end = pred["end"]

    merged_entities.append(Entity(current_type, current_start, current_end))
    return merged_entities


def convert_model_output_to_mapped_labels(model_output, mapping):
    """Map Entity objects to a target label mapping."""
    enhanced_mapping = enhance_mapping(mapping)
    mapped_entities = []
    for entity in model_output:
        mapped_type_list = enhanced_mapping.get(entity.e_type, ["O"])
        if mapped_type_list:
            mapped_type = mapped_type_list[0]
            mapped_entities.append(Entity(mapped_type, entity.start, entity.end))
    return mapped_entities


def bio_tags_to_entity_objects(tokens, labels):
    """Convert BIO tags back into character-span Entity objects."""
    entities = []
    current_entity = None
    current_char_idx = 0

    for token, label in zip(tokens, labels):
        token_len = len(token)
        if label.startswith("B-"):
            if current_entity:
                entities.append(current_entity)
            ent_type = label.split("-", 1)[1]
            current_entity = Entity(ent_type, current_char_idx, current_char_idx + token_len)
        elif label.startswith("I-"):
            ent_type = label.split("-", 1)[1]
            if current_entity and current_entity.e_type == ent_type:
                current_entity.end = current_char_idx + token_len
            else:
                if current_entity:
                    entities.append(current_entity)
                current_entity = Entity(ent_type, current_char_idx, current_char_idx + token_len)
        else:
            if current_entity:
                entities.append(current_entity)
                current_entity = None
        current_char_idx += token_len + 1

    if current_entity:
        entities.append(current_entity)
    return entities


def load_ner_pipeline(model_name="./securebert_ner_local"):
    """Load a Hugging Face token-classification pipeline from a local directory."""
    from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
    
    # local_files_only=True ensures it won't attempt to connect to the internet
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForTokenClassification.from_pretrained(model_name, local_files_only=True)
    
    return pipeline(
        "token-classification", 
        model=model, 
        tokenizer=tokenizer, 
        aggregation_strategy="simple"
    )

def evaluate_ner_entities(ground_truth_docs, inference_docs):
    """
    Evaluates NER performance at the entity level using SemEval schemas.
    
    Parameters:
    - ground_truth_docs: List of Lists containing Entity objects (Gold Standard)
    - inference_docs: List of Lists containing Entity objects (Model Predictions)
    """
    schemas = ['strict', 'exact', 'type', 'partial']
    metrics = {s: {'COR': 0, 'INC': 0, 'PAR': 0, 'MIS': 0, 'SPU': 0} for s in schemas}

    # Iterate through the document collections side-by-side
    for gt_ents, inf_ents in zip(ground_truth_docs, inference_docs):
        matched_gt = set()
        matched_inf = set()

        # 1. Assess overlapping matches and schema classification
        for g_idx, gt in enumerate(gt_ents):
            for i_idx, inf in enumerate(inf_ents):
                if i_idx in matched_inf:
                    continue

                # Quantify standard character overlap conditions
                overlap = max(0, min(gt.end, inf.end) - max(gt.start, inf.start) + 1) > 0
                exact_boundary = (gt.start == inf.start and gt.end == inf.end)
                same_type = (gt.e_type == inf.e_type)

                if overlap:
                    matched_gt.add(g_idx)
                    matched_inf.add(i_idx)

                    # --- Strict ---
                    if exact_boundary and same_type:
                        metrics['strict']['COR'] += 1
                    else:
                        metrics['strict']['INC'] += 1

                    # --- Exact ---
                    if exact_boundary:
                        metrics['exact']['COR'] += 1
                    else:
                        metrics['exact']['INC'] += 1

                    # --- Type ---
                    if same_type:
                        metrics['type']['COR'] += 1
                    else:
                        metrics['type']['INC'] += 1

                    # --- Partial ---
                    if exact_boundary:
                        metrics['partial']['COR'] += 1
                    else:
                        metrics['partial']['PAR'] += 1
                    break 

        # 2. Process Missing flags (Entities missed by model)
        for g_idx, gt in enumerate(gt_ents):
            if g_idx not in matched_gt:
                for s in schemas:
                    metrics[s]['MIS'] += 1

        # 3. Process Spurious flags (Hallucinated predictions)
        for i_idx, inf in enumerate(inf_ents):
            if i_idx not in matched_inf:
                for s in schemas:
                    metrics[s]['SPU'] += 1

    # 4. Compute Final Performance Metrics
    results = {}
    for s in schemas:
        m = metrics[s]
        pos = m['COR'] + m['INC'] + m['PAR'] + m['MIS']  
        act = m['COR'] + m['INC'] + m['PAR'] + m['SPU']  

        if s in ['strict', 'exact']:
            precision = m['COR'] / act if act > 0 else 0
            recall = m['COR'] / pos if pos > 0 else 0
        else:
            precision = (m['COR'] + 0.5 * m['PAR']) / act if act > 0 else 0
            recall = (m['COR'] + 0.5 * m['PAR']) / pos if pos > 0 else 0

        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        results[s] = {
            'metrics': m,
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1': round(f1, 4)
        }

    return results


def demo():
    tokens = ["APT28", "exploited", "CVE-2021-34527", "using", "Mimikatz", "."]
    expected_labels = ["B-HackOrg", "O", "B-Exp", "O", "B-Tool", "O"]
    text = tokens_to_text(tokens)
    ner = load_ner_pipeline()
    results = ner(text)
    print("NER results:", results)
    print("Consolidated:", consolidate_results(results))
    print("Entities:", hf_output_to_entities(results))
    mapped_entities = convert_model_output_to_mapped_labels(
            hf_output_to_entities(results),
            SECUREBERT_TO_DNRTI,
        )
    print(
        "Mapped:",
        mapped_entities,
    )
    mapped_expected_entities = bio_tags_to_entity_objects(tokens, expected_labels)
    print("Mapped Expected:", mapped_expected_entities)
    print(evaluate_ner_entities([mapped_expected_entities], [mapped_entities]))

    
if __name__ == "__main__":
    demo()



