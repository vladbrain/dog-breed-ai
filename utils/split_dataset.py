import os
import shutil
from sklearn.model_selection import train_test_split

def split_dataset(src_dir, train_dir, val_dir, val_ratio=0.2):
    # Create output folders if needed
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    for breed in os.listdir(src_dir):
        breed_path = os.path.join(src_dir, breed)
        if not os.path.isdir(breed_path):
            continue

        files = os.listdir(breed_path)
        if len(files) < 2:
            # Skip classes with too few images
            print(f"Skipped: {breed} (not enough images)")
            continue

        # Deterministic split for reproducibility
        train_files, val_files = train_test_split(
            files,
            test_size=val_ratio,
            random_state=42
        )

        os.makedirs(os.path.join(train_dir, breed), exist_ok=True)
        os.makedirs(os.path.join(val_dir, breed), exist_ok=True)

        # Copy files instead of moving (safer for experiments)
        for f in train_files:
            shutil.copy(
                os.path.join(breed_path, f),
                os.path.join(train_dir, breed, f)
            )

        for f in val_files:
            shutil.copy(
                os.path.join(breed_path, f),
                os.path.join(val_dir, breed, f)
            )

        print(f"Class: {breed}, train: {len(train_files)}, val: {len(val_files)}")

    print("\n✅ Dataset successfully split!")

if __name__ == "__main__":
    # Resolve project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Source images directory (before split)
    src_dir = os.path.join(project_root, "images")

    train_dir = os.path.join(project_root, "data/train")
    val_dir = os.path.join(project_root, "data/val")

    if not os.path.exists(src_dir):
        print(f"❌ Directory not found: {src_dir}")
    else:
        split_dataset(src_dir, train_dir, val_dir)
