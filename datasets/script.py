import pandas as pd
import os

# Load CSV
df = pd.read_csv("images.csv")

# Create labels folder
os.makedirs("labels", exist_ok=True)

# Get class list
classes = sorted(df['label'].unique())
class_map = {label: idx for idx, label in enumerate(classes)}

# Generate labels
for _, row in df.iterrows():
    image_id = row['image']
    label = row['label']
    class_id = class_map[label]

    # Since no bounding boxes, assume full image
    yolo_label = f"{class_id} 0.5 0.5 1.0 1.0\n"

    with open(f"labels/{image_id}.txt", "w") as f:
        f.write(yolo_label)

# Save class names for use in data.yaml
with open("classes.txt", "w") as f:
    for label in classes:
        f.write(f"{label}\n")

print("Done generating YOLO labels.")
