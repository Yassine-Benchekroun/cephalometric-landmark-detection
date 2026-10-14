import cv2
import numpy as np
from PIL import Image


def draw_overlay(image_np, coords):
    """
    Draws Steiner cephalometric analysis lines and landmark points on a 512x512 RGB numpy array.

    Parameters:
        image_np: uint8 numpy array of shape (512, 512, 3) in RGB format.
        coords: dictionary formatted as {'S': (x, y), 'N': (x, y), 'A': (x, y), 'B': (x, y)}.

    Returns:
        Modified RGB image numpy array.
    """
    img = image_np.copy()

    # CRITICAL: Convert all coordinate values to integers int(round(val))
    int_coords = {}
    for key, (x, y) in coords.items():
        int_coords[key] = (int(round(x)), int(round(y)))

    s = int_coords['S']
    n = int_coords['N']
    a = int_coords['A']
    b = int_coords['B']

    # Lines (in RGB order: Green=(0, 255, 0), Blue=(0, 0, 255))
    # S to N (green)
    cv2.line(img, s, n, (0, 255, 0), thickness=2, lineType=cv2.LINE_AA)
    # N to A (green)
    cv2.line(img, n, a, (0, 255, 0), thickness=2, lineType=cv2.LINE_AA)
    # N to B (blue)
    cv2.line(img, n, b, (0, 0, 255), thickness=2, lineType=cv2.LINE_AA)

    # Cyan filled circles (radius 5) in RGB order: Cyan=(0, 255, 255)
    for label, pt in [('S', s), ('N', n), ('A', a), ('B', b)]:
        cv2.circle(img, pt, radius=5, color=(0, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
        # Add text labels next to the points
        text_pos = (pt[0] + 8, pt[1] + 5)
        cv2.putText(
            img,
            label,
            text_pos,
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5,
            color=(255, 255, 255),
            thickness=1,
            lineType=cv2.LINE_AA
        )

    return img


if __name__ == "__main__":
    # Create a black 512x512 RGB image
    black_image = np.zeros((512, 512, 3), dtype=np.uint8)

    # Dummy floating point coordinates to verify int rounding
    dummy_coords = {
        'S': (200.4, 150.8),
        'N': (350.2, 150.1),
        'A': (320.7, 280.3),
        'B': (300.1, 350.6)
    }

    # Render overlay
    rendered_image = draw_overlay(black_image, dummy_coords)

    # Save output to test_render.jpg (converting RGB to BGR for cv2.imwrite)
    bgr_rendered = cv2.cvtColor(rendered_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite("test_render.jpg", bgr_rendered)
    print("Successfully rendered overlay and saved to test_render.jpg")
