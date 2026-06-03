import pandas as pd
from tqdm import tqdm  # Helpful progress bar tracking
from load_dataset import load_dataset
from convert_labels_to_dnrti import preprocess_dataset_labels
from model_evaluation_utils import *

def evaluate_dataframe(df, token_col, bio_label_col, mapping_dict, model_name="CyberPeace-Institute/SecureBERT-NER"):
    """
    Runs entity-level metrics across a pandas DataFrame containing text validation sequences.
    
    Parameters:
    - df: The pandas DataFrame.
    - token_col: Name of the column containing lists of tokens.
    - bio_label_col: Name of the column containing lists of correct validation BIO tags.
    - mapping_dict: Label dictionary alignment schema (e.g., SECUREBERT_TO_DNRTI).
    """
    # 1. Initialize the inference pipeline engine
    print(f"Initializing inference pipeline with model: {model_name}...")
    ner_pipeline = load_ner_pipeline(model_name)
    
    ground_truth_dataset = []
    inference_dataset = []
    
    print("Processing DataFrame sequences and running model inference...")
    # 2. Iterate through each row using an interactive progress bar loop
    for _, row in tqdm(df.iterrows(), total=len(df)):
        row_tokens = row[token_col]
        row_bio_tags = row[bio_label_col]
        
        # --- Handle Ground Truth Processing ---
        # Parse the reference gold standard tag strings into explicit Entity objects
        gt_entities = bio_tags_to_entity_objects(row_tokens, row_bio_tags)
        ground_truth_dataset.append(gt_entities)
        
        # --- Handle Model Prediction Processing ---
        # Generate raw unstructured text sequence to pass into Hugging Face pipeline
        reconstructed_text = tokens_to_text(row_tokens)
        
        # Run inference text pass
        raw_pipeline_output = ner_pipeline(reconstructed_text)
        
        # Parse output dictionary tags into base Entity objects
        base_predicted_entities = hf_output_to_entities(raw_pipeline_output)

        # Apply normalization translation layer aligning labels to target schema namespaces
        mapped_predicted_entities = convert_model_output_to_mapped_labels(
            base_predicted_entities, 
            mapping_dict
        )
        inference_dataset.append(mapped_predicted_entities)
        
    # 3. Compute structural SemEval evaluation values over the total dataset collection
    print("\nCalculating SemEval Entity-Level Metrics Report...")
    # print(ground_truth_dataset)
    # print('Inference:\n', inference_dataset)
    evaluation_report = evaluate_ner_entities(ground_truth_dataset, inference_dataset)
    
    return evaluation_report

def main():
    dataset = load_dataset("DNRTI")
    dataset = preprocess_dataset_labels(dataset)
    valid_dataset = dataset["valid"]
    print(evaluate_dataframe(valid_dataset.iloc[:], 'tokens', "securebert_labels", SECUREBERT_TO_DNRTI, model_name="./securebert_ner_local"))


if __name__ == "__main__":
    main()
