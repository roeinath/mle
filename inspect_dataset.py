from load_dataset import load_dataset
from convert_labels_to_dnrti import preprocess_dataset_labels

# Shows some data about the dataset - for initial understanding and debugging

def inspect_dataset(dataset):
    print("\nSplits:")
    for split, df in dataset.items():
        print(f"\n{split}", len(df))
        unique_labels = sorted({label for label_list in df["labels"] for label in label_list})
        print("Labels:")
        print(unique_labels)


def main():
    dataset = load_dataset("DNRTI")
    inspect_dataset(dataset)
    dataset = preprocess_dataset_labels(dataset)
    print("\nExample train row:")
    print(dataset["train"].iloc[1])


if __name__ == "__main__":
    main()
