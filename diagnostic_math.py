import math
import numpy as np


def calculate_angle(vertex, point1, point2):
    """
    Computes the angle in degrees between vector (point1 - vertex) and vector (point2 - vertex).
    Handles division by zero and clips values to [-1.0, 1.0] before computing arccos.
    """
    vertex = np.array(vertex, dtype=float)
    point1 = np.array(point1, dtype=float)
    point2 = np.array(point2, dtype=float)

    v1 = point1 - vertex
    v2 = point2 - vertex

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    dot_product = np.dot(v1, v2)
    cosine_angle = dot_product / (norm1 * norm2)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    angle_rad = np.arccos(cosine_angle)
    angle_deg = float(np.degrees(angle_rad))

    return angle_deg


def calculate_steiner_analysis(coords):
    """
    Calculates Steiner cephalometric analysis (SNA, SNB, ANB angles and Skeletal Class).

    coords is a dictionary formatted as:
    {'S': (x, y), 'N': (x, y), 'A': (x, y), 'B': (x, y)}
    """
    s = coords['S']
    n = coords['N']
    a = coords['A']
    b = coords['B']

    # SNA angle (vertex N, points S and A)
    sna = calculate_angle(vertex=n, point1=s, point2=a)

    # SNB angle (vertex N, points S and B)
    snb = calculate_angle(vertex=n, point1=s, point2=b)

    # ANB angle
    anb = sna - snb

    # Skeletal Classification
    if anb < 0:
        skeletal_class = "Class III"
    elif anb > 4:
        skeletal_class = "Class II"
    else:
        skeletal_class = "Class I"

    return {
        'SNA': float(sna),
        'SNB': float(snb),
        'ANB': float(anb),
        'Class': skeletal_class
    }


if __name__ == "__main__":
    # Dummy coordinates for demonstration
    dummy_coords = {
        'S': (800.0, 1000.0),
        'N': (1400.0, 1000.0),
        'A': (1300.0, 1300.0),
        'B': (1250.0, 1400.0)
    }

    result = calculate_steiner_analysis(dummy_coords)
    print("Steiner Analysis Results:")
    for key, val in result.items():
        if isinstance(val, float):
            print(f"  {key}: {val:.2f}°")
        else:
            print(f"  {key}: {val}")
