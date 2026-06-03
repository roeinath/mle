CYNER_TO_DNRTI = {
    "Organization": ["HackOrg", "SecTeam", "Idus", "Org"],
    "System": ["OffAct", "Way"],
    "Vulnerability": ["Exp"],
    "Malware": ["Tool"],
    "Indicator": ["SamFile"],
    "O": ["O"]
}

SECUREBERT_TO_DNRTI = {
    "APT": ["HackOrg"],
    "SECTEAM": ["SecTeam"],
    "IDTY": ["Idus", "Org"],
    "ACT": ["OffAct", "Way"],
    "OS": ["OffAct", "Way"],
    "TOOL": ["OffAct", "Way"],
    "VULID": ["Exp"],
    "VULNAME": ["Exp"],
    "MAL": ["Tool"],
    "FILE": ["SamFile"],
    "DOM": [],
    "ENCR": [],
    "IP": [],
    "URL": [],
    "MD5": [],
    "PROT": [],
    "EMAIL": [],
    "SHA1": [],
    "SHA2": [],
    "TIME": ["Time"],
    "LOC": ["Area"],
    "O": ["O"]
}


def enhance_mapping(mapping):
    """Add B- and I- versions of entity labels to a mapping."""
    enhanced = {'O': ["O"]}
    for key, values in mapping.items():
        enhanced[key] = values
        if key != "O":
            enhanced[f"B-{key}"] = [f"B-{value}" for value in values]
            enhanced[f"I-{key}"] = [f"I-{value}" for value in values]
    return enhanced


def create_dataset_labels_mapping(mapping):
    """Build a label lookup table from enhanced mapping values to a canonical label."""
    label_map = {}
    for same_labels in mapping.values():
        if same_labels:
            canonical = same_labels[0]
            for label in same_labels:
                label_map[label] = canonical
    return label_map


ENHANCED_CYNER_MAPPING = enhance_mapping(CYNER_TO_DNRTI)
ENHANCED_SECUREBERT_MAPPING = enhance_mapping(SECUREBERT_TO_DNRTI)
CYNER_LABEL_MAP = create_dataset_labels_mapping(ENHANCED_CYNER_MAPPING)
SECUREBERT_LABEL_MAP = create_dataset_labels_mapping(ENHANCED_SECUREBERT_MAPPING)


def map_labels(labels, label_map):
    """Map a sequence of labels through a lookup table with fallback to 'O'."""
    return [label_map.get(label, "O") for label in labels]


def preprocess_dataset_labels(dataset):
    """Add cyner_labels and securebert_labels columns to each split."""
    for split, df in dataset.items():
        df["cyner_labels"] = df["labels"].apply(lambda labels: map_labels(labels, CYNER_LABEL_MAP))
        df["securebert_labels"] = df["labels"].apply(lambda labels: map_labels(labels, SECUREBERT_LABEL_MAP))
    return dataset
