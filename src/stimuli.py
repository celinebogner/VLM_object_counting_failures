import numpy as np
from PIL import Image, ImageDraw
import sys

def place_items(n, radii, canvas_size, margin, min_gap, rng, max_tries):
    ''' 
    Args:
        n: number of dots to place
        radii (array of length n): radius of each dot 
        canvas_size (int): dimensions of canvas
        margin: minimum distance from canvas edges
        min_gap: minimum separation between dots
        rng: random number generator
        max_tries: maximum number of placement attempts

    Returns:
        (n, 2) array of centers
        none if any dot couldn't be placed
    '''

    radii = np.asarray(radii)
    centers = np.empty((n, 2))

    for i in range(n):
        radius = radii[i]
        placed = False

        # calculate valid sampling bounds
        x_min = radius + margin
        x_max = canvas_size - radius - margin
        y_min = radius + margin
        y_max = canvas_size - radius - margin

        for attempt in range(max_tries):
            # generate candidate center for dot i
            x = rng.uniform(x_min, x_max)
            y = rng.uniform(y_min, y_max)
            candidate = np.array([x, y])

            # retrieve previously placed dots
            previous_centers = centers[:i]
            previous_radii = radii[:i]

            # calculate distances to previous dots
            distances = np.linalg.norm(
                previous_centers - candidate,
                axis=1
            )

            # calculate minimum allowed distances
            min_distances = radius + previous_radii + min_gap
  
            # check whether candidate is valid
            valid = np.all(distances >= min_distances)
  
            if valid:
                centers[i] = candidate
                placed = True
                break

        if not placed:
            return None

    return centers

def check_centers(centers, radii, canvas_size, margin, min_gap):
    """Check that stimuli do not overlap and stay entirely within the canvas.
    
    Args:
        centers: (n, 2) array of centers
        radii (array of length n): radius of each dot 
        canvas_size (int): dimensions of canvas
        margin: minimum distance from canvas edges
        min_gap: minimum separation between dots

    Returns:
        nothing on success

    Raises:
        AssertionError on failure
    """
    radii = np.asarray(radii)
    n = len(centers)

    for i in range(n):
        for j in range(i + 1, n):
            distance = np.linalg.norm(centers[i] - centers[j])
            min_distance = radii[i] + radii[j] + min_gap

            assert distance >= min_distance

    x = centers[:, 0]
    y = centers[:, 1]

    assert np.all(
        (x >= margin + radii) &
        (x <= canvas_size - margin - radii) &
        (y >= margin + radii) &
        (y <= canvas_size - margin - radii)
    )

def draw(centers, radii, canvas_size):
    """Draw black dots on a white square canvas.

    Args:
        centers: (n, 2) array of centers
        radii (array of length n): radius of each dot
        canvas_size (int): dimensions of canvas

    Returns:
        PIL Image containing the rendered stimulus
    """
    # create blank canvas
    image = Image.new(
        "RGB",
        (canvas_size, canvas_size),
        "white"
    )

    # create drawing object
    drawer = ImageDraw.Draw(image)

    # draw each circle
    for (x, y), r in zip(centers, radii, strict=True):
        # calculate bounding box
        bounding_box = (
            x - r,
            y - r,
            x + r,
            y + r
        )

        # draw black circle
        drawer.ellipse(bounding_box, fill="black")

    return image

def make_record(condition, rep, centers, radii, seed):
    """Package stimulus information into a metadata dictionary.

    Args:
        condition: experimental condition
        rep: repetition number
        centers: (n, 2) array of dot centers
        radii: array of dot radii
        seed: seed sequence [condition_idx, n, rep]

    Returns:
        Dictionary containing stimulus metadata
    """
    n = len(centers)
    image_id = f"{condition}_n{n:02d}_r{rep:02d}"
    file = f"images/{image_id}.png"

    centers = centers.tolist()
    radii = radii.tolist()

    record = {
        "image_id": image_id,
        "file": file,
        "condition": condition,
        "n": n,
        "centers": centers,
        "radii": radii,
        "seed": list(seed)
    }

    return record