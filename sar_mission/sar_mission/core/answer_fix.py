"""Last fixes to the answer positions before they are written (arena frame, metres).

10 Dec: the localizer's drift put cards outside the court (x = -18 cm, 649-656 cm on a 638 cm wall);
the judges can only score positions on the court.
"""


def clamp_to_court(ax, ay, size_x, size_y, margin=0.02):
    """Arena position pulled onto the court (margin m inside the walls)."""
    return (min(max(float(ax), margin), float(size_x) - margin),
            min(max(float(ay), margin), float(size_y) - margin))
