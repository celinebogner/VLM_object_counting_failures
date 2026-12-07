import numpy as np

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
        None if any dot couldn't be placed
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