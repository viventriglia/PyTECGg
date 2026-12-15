import numpy as np

ALTITUDE_KM = 350
ALTITUDE_M = 1_000 * ALTITUDE_KM
RESOLUTION = 1  # Grid resolution in degrees
LONGITUDES = np.arange(-180, 180 + RESOLUTION, RESOLUTION)
LATITUDES = np.arange(-90, 90 + RESOLUTION, RESOLUTION)

# BeiDou geostationary satellites: their pierce points barely move, so the
# fit cannot separate their bias from the TEC above them
BDS_GEO = ["C01", "C02", "C03", "C04", "C05", "C59", "C60", "C61", "C62"]
