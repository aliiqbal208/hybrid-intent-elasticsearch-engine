from __future__ import annotations
from typing import Any

# Copied data only (no logic): occasion keyword → canonical occasion name
OCCASION_MAPPINGS: dict[str, str] = {
    "christmas": "Christmas",
    "xmas": "Christmas",
    "holiday": "Christmas",
    "mother's day": "Mother's Day",
    "mothers day": "Mother's Day",
    "father's day": "Father's Day",
    "fathers day": "Father's Day",
    "halloween": "Halloween",
    "valentine's day": "Valentine's Day",
    "valentines day": "Valentine's Day",
    "birthday": "Birthday",
    "anniversary": "Anniversary",
    "graduation": "Graduation",
    "wedding": "Wedding",
    "baby shower": "Baby Shower",
    "housewarming": "Housewarming",
}

# Relationship mapping: relationship terms → gender + age hints
# Based on your comprehensive relations list
RELATIONSHIP_MAPPINGS: dict[str, dict[str, Any]] = {
    # Father variations
    "father": {"gender": "male", "age_min": 35, "age_max": 70},
    "dad": {"gender": "male", "age_min": 35, "age_max": 70},
    "daddy": {"gender": "male", "age_min": 35, "age_max": 70},
    "step father": {"gender": "male", "age_min": 35, "age_max": 70},
    "stepfather": {"gender": "male", "age_min": 35, "age_max": 70},
    "father-in-law": {"gender": "male", "age_min": 50, "age_max": 80},
    "father in law": {"gender": "male", "age_min": 50, "age_max": 80},
    
    # Mother variations
    "mother": {"gender": "female", "age_min": 35, "age_max": 70},
    "mom": {"gender": "female", "age_min": 35, "age_max": 70},
    "mommy": {"gender": "female", "age_min": 35, "age_max": 70},
    "step mother": {"gender": "female", "age_min": 35, "age_max": 70},
    "stepmother": {"gender": "female", "age_min": 35, "age_max": 70},
    "mother-in-law": {"gender": "female", "age_min": 50, "age_max": 80},
    "mother in law": {"gender": "female", "age_min": 50, "age_max": 80},
    
    # Siblings
    "brother": {"gender": "male", "age_min": 10, "age_max": 50},
    "sister": {"gender": "female", "age_min": 10, "age_max": 50},
    "step brother": {"gender": "male", "age_min": 10, "age_max": 50},
    "stepbrother": {"gender": "male", "age_min": 10, "age_max": 50},
    "step sister": {"gender": "female", "age_min": 10, "age_max": 50},
    "stepsister": {"gender": "female", "age_min": 10, "age_max": 50},
    "cousin": {"gender": "", "age_min": 5, "age_max": 50},  # No specific gender
    
    # Children
    "son": {"gender": "male", "age_min": 5, "age_max": 30},
    "daughter": {"gender": "female", "age_min": 5, "age_max": 30},
    "step son": {"gender": "male", "age_min": 5, "age_max": 30},
    "stepson": {"gender": "male", "age_min": 5, "age_max": 30},
    "step daughter": {"gender": "female", "age_min": 5, "age_max": 30},
    "stepdaughter": {"gender": "female", "age_min": 5, "age_max": 30},
    
    # Partners
    "husband": {"gender": "male", "age_min": 25, "age_max": 65},
    "wife": {"gender": "female", "age_min": 25, "age_max": 65},
    "boyfriend": {"gender": "male", "age_min": 18, "age_max": 40},
    "girl friend": {"gender": "female", "age_min": 18, "age_max": 40},
    "girlfriend": {"gender": "female", "age_min": 18, "age_max": 40},
    
    # Grandparents
    "grand father": {"gender": "male", "age_min": 60, "age_max": 90},
    "grandfather": {"gender": "male", "age_min": 60, "age_max": 90},
    "grandpa": {"gender": "male", "age_min": 60, "age_max": 90},
    "grand mother": {"gender": "female", "age_min": 60, "age_max": 90},
    "grandmother": {"gender": "female", "age_min": 60, "age_max": 90},
    "grandma": {"gender": "female", "age_min": 60, "age_max": 90},
    "great grand mother": {"gender": "female", "age_min": 70, "age_max": 100},
    "great grandmother": {"gender": "female", "age_min": 70, "age_max": 100},
    
    # Grandchildren
    "grandson": {"gender": "male", "age_min": 5, "age_max": 25},
    "grand daughter": {"gender": "female", "age_min": 5, "age_max": 25},
    "granddaughter": {"gender": "female", "age_min": 5, "age_max": 25},
    
    # Extended family
    "uncle": {"gender": "male", "age_min": 30, "age_max": 70},
    "aunt": {"gender": "female", "age_min": 30, "age_max": 70},
    "nephew": {"gender": "male", "age_min": 5, "age_max": 25},
    "niece": {"gender": "female", "age_min": 5, "age_max": 25},
    
    # Godparents
    "god father": {"gender": "male", "age_min": 40, "age_max": 70},
    "godfather": {"gender": "male", "age_min": 40, "age_max": 70},
    "god mother": {"gender": "female", "age_min": 40, "age_max": 70},
    "godmother": {"gender": "female", "age_min": 40, "age_max": 70},
    
    # Friends
    "friend": {"gender": "", "age_min": 10, "age_max": 60},  # No specific gender
    "bff": {"gender": "", "age_min": 10, "age_max": 40},  # No specific gender
}


