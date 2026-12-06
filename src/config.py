# ==============================================================================
# OPTIMIZED DETECTION CONFIGURATIONS
# ==============================================================================

EDGE_CONFIG = {
    # Preprocessing
    "kernel_size": 5,
    "sigma": 0,
    "sharpening_strength": 0.0,

    # Canny edge detection
    "low_threshold": 30,
    "high_threshold": 90,

    # Canny morphological closing
    "use_closing": True,
    "closing_kernel_width": 3,
    "closing_kernel_height": 3,
    "closing_iterations": 1,

    # Sobel edge detection
    "use_sobel": True,
    "sobel_kernel_size": 3,
    "sobel_threshold": None,

    # Multi-scale Sobel closing
    "sobel_closing_widths": [11, 25, 41],
    "sobel_closing_height": 3,
    "sobel_closing_iterations": 1,

    # Geometric filtering
    "min_aspect_ratio": 1.5,
    "max_aspect_ratio": 3.0,
    "min_relative_area": 0.10,
    "max_relative_area": 10.0,
    "min_rectangularity": 0.30,

    # Aspect ratio scoring
    "target_aspect_ratio": 2.0,
    "aspect_ratio_weight": 0.25,
    "aspect_ratio_std": None,

    # Rectangularity scoring
    "rectangularity_weight": 0.35,

    # Edge density scoring
    "edge_density_weight": 0.20,
    "target_edge_density": 0.22,
    "edge_density_std": 0.10,

    # Relative area scoring
    "area_weight": 0.20,
    "target_area": 0.5364,
    "area_std": 1.0
}


COLOR_CONFIG = {
    # HSV thresholding
    "min_hue": 0,
    "max_hue": 179,
    "min_saturation": 0,
    "max_saturation": 110,
    "min_value": 130,
    "max_value": 255,

    # Morphological opening
    "opening_kernel_width": 3,
    "opening_kernel_height": 3,
    "opening_iterations": 1,

    # Morphological closing
    "closing_kernel_width": 3,
    "closing_kernel_height": 3,
    "closing_iterations": 1,

    # Geometric filtering
    "min_aspect_ratio": 1.5,
    "max_aspect_ratio": 3.0,
    "min_relative_area": 0.15,
    "max_relative_area": 25.0,
    "min_rectangularity": 0.50,

    # Candidate scoring
    "target_aspect_ratio": 2.0,
    "aspect_ratio_weight": 0.25,
    "rectangularity_weight": 0.75
}

PERSPECTIVE_CONFIG = {
    "padding_ratio": 0.15,
    "kernel_size": 5,
    "sigma": 0,
    "low_threshold": 30,
    "high_threshold": 90,
    "epsilon_ratio": 0.02,
    "min_iou": 0.70,
    "use_closing": True,
    "closing_kernel_width": 3,
    "closing_kernel_height": 3
}