import numpy as np
import json
from pathlib import Path
from PIL import Image
from stimuli import place_items, check_centers, draw, make_record

# Experimental settings
CANVAS_SIZE = 512
MARGIN = 20
MIN_GAP = 5
MAX_TRIES = 1000

FIXED_RADIUS = 20
TOTAL_AREA = 10 * np.pi * FIXED_RADIUS**2

N_REPS = 10
CONDITIONS = ["size", "area"]

# Output directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STIMULI_DIR = PROJECT_ROOT / "data" / "stimuli"
IMAGES_DIR = STIMULI_DIR / "images"

# Generate stimuli
def main():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    metadata_path = STIMULI_DIR / "metadata.jsonl"

    with open(metadata_path, "w") as metadata_file:
        for condition_idx, condition in enumerate(CONDITIONS):
            for n in range (1, 21):
                for rep in range(N_REPS):
                    seed = [condition_idx, n, rep]
                    rng = np.random.default_rng(seed)

                    if condition == "size":
                        radius = FIXED_RADIUS
                    elif condition == "area":
                        radius = np.sqrt(TOTAL_AREA / (n * np.pi))

                    radii = np.full(n, radius)

                    centers = place_items(
                        n,
                        radii,
                        CANVAS_SIZE,
                        MARGIN,
                        MIN_GAP,
                        rng,
                        MAX_TRIES
                    )

                    if centers is None:
                        raise RuntimeError(
                            f"Could not place {n} dots for {condition}, repetition {rep}"
                        )

                    check_centers(
                        centers,
                        radii,
                        CANVAS_SIZE,
                        MARGIN,
                        MIN_GAP
                    )

                    image = draw(
                        centers,
                        radii,
                        CANVAS_SIZE
                    )

                    record = make_record(
                        condition,
                        rep,
                        centers,
                        radii,
                        seed
                    )

                    image_path = STIMULI_DIR / record["file"]
                    image.save(image_path)

                    metadata_file.write(
                        json.dumps(record) + "\n"
                    )

                    print(f"Generated {record['image_id']}")

if __name__ == "__main__":
    main()