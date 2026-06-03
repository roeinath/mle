from transformers import AutoTokenizer, AutoModelForTokenClassification

model_name = "CyberPeace-Institute/SecureBERT-NER"
local_dir = "./securebert_ner_local"

# Download and save locally
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.save_pretrained(local_dir)

model = AutoModelForTokenClassification.from_pretrained(model_name)
model.save_pretrained(local_dir)

print(f"Model saved locally to {local_dir}")