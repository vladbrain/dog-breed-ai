import os
from PIL import Image

def check_images(root_dir):
    # Simple dataset integrity check
    total_images = 0
    broken_files = []

    print(f"Checking images in: {root_dir}\n")

    for breed in os.listdir(root_dir):
        breed_path = os.path.join(root_dir, breed)
        if not os.path.isdir(breed_path):
            continue

        files = os.listdir(breed_path)
        count = 0

        for f in files:
            img_path = os.path.join(breed_path, f)
            try:
                # verify() checks file integrity without fully loading the image
                with Image.open(img_path) as img:
                    img.verify()
                count += 1
                total_images += 1
            except Exception:
                broken_files.append(img_path)

        print(f"Class: {breed}, images: {count}")

    print("\nTotal images checked:", total_images)
    print("Broken files found:", len(broken_files))

    if broken_files:
        print("\nBroken file list:")
        for f in broken_files:
            print(f)

if __name__ == "__main__":
    # Resolve project root regardless of where script is run from
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    train_dir = os.path.join(project_root, "data/train")
    val_dir = os.path.join(project_root, "data/val")

    for d in [train_dir, val_dir]:
        if os.path.exists(d):
            check_images(d)
        else:
            print(f"Directory not found: {d}")
