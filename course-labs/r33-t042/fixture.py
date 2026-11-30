
"""
Synthetic fixture for R33-T042.

These six points are simulated data used only for
pipeline verification, not real-world performance claims.
"""

IS_SYNTHETIC = True
SCHEMA = ("record_id", "x1", "x2")

RECORDS = [
    {"record_id": "P1", "x1": 0, "x2": 0},
    {"record_id": "P2", "x1": 0, "x2": 1},
    {"record_id": "P3", "x1": 1, "x2": 0},
    {"record_id": "P4", "x1": 5, "x2": 5},
    {"record_id": "P5", "x1": 5, "x2": 6},
    {"record_id": "P6", "x1": 6, "x2": 5},
]

CENTROIDS = [
    (0, 0),
    (5, 5),
]


def nearest_centroid(record, centroids=CENTROIDS):
    """Return the index of the nearest centroid."""
    distances = [
        (record["x1"] - x) ** 2 + (record["x2"] - y) ** 2
        for x, y in centroids
    ]
    return distances.index(min(distances))


if __name__ == "__main__":
    assignments = [nearest_centroid(r) for r in RECORDS]
    print("Record IDs:", [r["record_id"] for r in RECORDS])
    print("Cluster assignments:", assignments)
