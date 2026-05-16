from datasets import load_dataset
import cv2
import numpy as np
import os

os.makedirs("preprocessed_samples", exist_ok=True)

dataset = load_dataset("beans", split="train[:5]")

for idx, item in enumerate(dataset):
    image = np.array(item["image"])

    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    resized = cv2.resize(image, (224, 224))

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    normalized = gray / 255.0

    blurred = cv2.GaussianBlur(normalized, (5, 5), 0)
    
    flipped = cv2.flip(resized, 1)

    height, width = flipped.shape[:2]

    matrix = cv2.getRotationMatrix2D(
        (width / 2, height / 2),
        15,
        1
    )

    rotated = cv2.warpAffine(
        flipped,
        matrix,
        (width, height)
    )
    
    save_image = (blurred * 255).astype(np.uint8)
    
    cv2.imwrite(
        f"preprocessed_samples/sample_{idx}.jpg",
        save_image
    )

    print(f"{idx} 저장 완료")

