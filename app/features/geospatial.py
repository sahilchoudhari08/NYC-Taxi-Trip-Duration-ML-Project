from __future__ import annotations

import numpy as np


def haversine_km(
    pickup_lat: np.ndarray,
    pickup_lng: np.ndarray,
    dropoff_lat: np.ndarray,
    dropoff_lng: np.ndarray,
) -> np.ndarray:
    """
    Vectorized Haversine distance in kilometers.
    Inputs are numpy arrays in degrees.
    """
    r = 6371.0088  # mean Earth radius (km)
    lat1 = np.radians(pickup_lat)
    lon1 = np.radians(pickup_lng)
    lat2 = np.radians(dropoff_lat)
    lon2 = np.radians(dropoff_lng)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return r * c

