# Image preprocessing
PREPROCESSING_CONFIG = {
    "max_dimension": 1280,
    "kernel_size": 5,
    "sigma": 0
}


# Edge-based detection
EDGE_CONFIG = {
    # Canny edge detection
    "low_threshold": 30,
    "high_threshold": 90,

    # Canny morphological closing
    "closing_kernel": (5, 3),

    # Sobel edge detection
    "sobel_kernel_size": 3,

    # Sobel morphological closing
    "sobel_closing_kernel": (15, 3)
}


# Color-based detection
COLOR_CONFIG = {
    "lower_hsv": (0, 0, 130),
    "upper_hsv": (179, 150, 255),
    "opening_kernel": (3, 3),
    "closing_kernel": (3, 3)
}


# Candidate filtering
CANDIDATE_CONFIG = {
    "min_aspect_ratio": 1.2,
    "max_aspect_ratio": 6.0,
    "min_relative_area": 0.05,
    "max_relative_area": 30.0,
    "min_rectangularity": 0.30
}


# Perspective correction
PERSPECTIVE_CONFIG = {
    "padding_ratio": 0.15,
    "epsilon_ratio": 0.02
}

CHARACTER_STRUCTURE_CONFIG = {
    "normalized_height": 100,
    "min_height_ratio": 0.25,
    "max_height_ratio": 0.85,
    "min_width_height_ratio": 0.10,
    "max_width_height_ratio": 1.0,
    "min_fill_ratio": 0.15,
    "max_fill_ratio": 0.90,
    "min_components": 3,
    "target_components": 6
}
SCORING_CONFIG = {
    "target_aspect_ratio": 2.0,
    "rectangularity_weight": 0.20,
    "character_structure_weight": 0.35,
    "aspect_ratio_weight": 0.45,
    "min_structure_score": 0.01
}