"""
split_dataset.py
-------------------
Day 3, part 1 (Part 4): splits the real dataset into train/test PER CLASS,
handling the severe imbalance found in Day 2's class distribution
correctly:

  - Classes with 1 example: ALL goes to train, NONE to test (there's
    nothing to hold out). These are tracked separately so later accuracy
    reporting can explicitly exclude them -- reporting "accuracy" on a
    class with 0 test examples would be meaningless.
  - Classes with 2+ examples: roughly 80/20 split, but ALWAYS keeps at
    least 1 example in test (so evaluation is possible) and at least 1 in
    train (so learning is possible), even for very small classes.

This is NOT sklearn's train_test_split with stratify=True -- that requires
every class to have at least 2 examples, which breaks immediately on our
6 singleton classes. This is custom, explicit logic for exactly this
situation.
"""

import os
import shutil
import random


def split_class_files(files, test_fraction=0.2, min_train=1, min_test=1, seed=42):
    """
    Splits one class's file list into (train_files, test_files).
    Returns (train_files, test_files) -- test_files will be EMPTY if there
    are too few examples to hold anything out (i.e. exactly 1 example).
    """
    rng = random.Random(seed)
    files = list(files)
    rng.shuffle(files)

    n = len(files)
    if n < 2:
        # Cannot split at all -- everything goes to train, nothing to test.
        return files, []

    n_test = max(min_test, round(n * test_fraction))
    n_test = min(n_test, n - min_train)  # never take so many test examples that train is empty
    n_test = max(n_test, 0)

    test_files = files[:n_test]
    train_files = files[n_test:]
    return train_files, test_files


def split_dataset(input_folder, output_folder, test_fraction=0.2, seed=42):
    """
    input_folder: the real_dataset/ folder from build_real_dataset.py
                  (one subfolder per class, containing that class's images)
    output_folder: creates output_folder/train/<class>/ and
                  output_folder/test/<class>/
    """
    classes = sorted(d for d in os.listdir(input_folder)
                      if os.path.isdir(os.path.join(input_folder, d)))

    single_example_classes = []
    summary = []

    for cls in classes:
        cls_folder = os.path.join(input_folder, cls)
        files = [f for f in os.listdir(cls_folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

        train_files, test_files = split_class_files(files, test_fraction=test_fraction, seed=seed)

        if not test_files:
            single_example_classes.append(cls)

        for split_name, split_files in [("train", train_files), ("test", test_files)]:
            out_dir = os.path.join(output_folder, split_name, cls)
            os.makedirs(out_dir, exist_ok=True)
            for f in split_files:
                shutil.copy(os.path.join(cls_folder, f), os.path.join(out_dir, f))

        summary.append((cls, len(train_files), len(test_files)))

    print(f"{'Class':<8}{'Train':<8}{'Test':<8}")
    for cls, n_train, n_test in summary:
        flag = "  <-- no test data (train-only)" if n_test == 0 else ""
        print(f"{cls:<8}{n_train:<8}{n_test:<8}{flag}")

    print(f"\n{len(single_example_classes)} class(es) have NO test examples "
          f"(train-only): {single_example_classes}")
    print("Accuracy reporting later must EXCLUDE these classes -- there is no way to")
    print("measure generalization on a class with zero held-out examples.")

    return summary, single_example_classes


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python split_dataset.py <real_dataset_folder> <output_folder>")
        sys.exit(1)
    split_dataset(sys.argv[1], sys.argv[2])