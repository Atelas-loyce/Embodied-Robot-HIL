"""Read-only tools over a single mission's vision tracks. No simulator access."""


def list_discoveries(cubes):
    """Confirmed tracks by first observation; equal timestamps use creation ID."""
    return sorted(
        (dict(id=q["id"], first_seen=q["first_seen"], status=q["status"])
         for q in cubes if q["seen"] >= 2 and "first_seen" in q),
        key=lambda item: (item["first_seen"], item["id"]),
    )


def available_actions(candidates):
    """The only callable motion skills are exploration and vetted track IDs."""
    return ["explore_frontier", *sorted(candidates, key=candidates.get)]
