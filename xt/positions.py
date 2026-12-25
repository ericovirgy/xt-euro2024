"""StatsBomb position names to detailed roles and comparison families.

Unknown names (including "Substitute") map to None. Nothing is guessed.
"""

_SIDES = ("Left ", "Right ")
_DETAIL = {
    "Goalkeeper": "Goalkeeper",
    "Back": "Full Back",
    "Wing Back": "Wing Back",
    "Center Back": "Centre Back",
    "Defensive Midfield": "Defensive Midfield",
    "Center Midfield": "Central Midfield",
    "Midfield": "Wide Midfield",
    "Attacking Midfield": "Attacking Midfield",
    "Wing": "Winger",
    "Center Forward": "Centre Forward",
    "Striker": "Centre Forward",
    "Secondary Striker": "Second Striker",
}
FAMILY = {
    "Goalkeeper": "GK",
    "Centre Back": "CB",
    "Full Back": "FB",
    "Wing Back": "FB",
    "Defensive Midfield": "MID",
    "Central Midfield": "MID",
    "Wide Midfield": "AM/W",
    "Attacking Midfield": "AM/W",
    "Winger": "AM/W",
    "Centre Forward": "ST",
    "Second Striker": "ST",
}
FAMILY_LABEL = {
    "GK": "Goalkeepers",
    "CB": "Centre backs",
    "FB": "Full and wing backs",
    "MID": "Central midfielders",
    "AM/W": "Attacking midfielders and wingers",
    "ST": "Forwards",
}


def detailed_role(name):
    if not name:
        return None
    if name in (
        "Center Back",
        "Center Forward",
        "Center Midfield",
        "Center Defensive Midfield",
        "Center Attacking Midfield",
    ):
        key = {
            "Center Defensive Midfield": "Defensive Midfield",
            "Center Attacking Midfield": "Attacking Midfield",
        }.get(name, name)
        return _DETAIL[key]
    for side in _SIDES:
        if name.startswith(side):
            rest = name[len(side) :]
            # "Left Center Back" / "Right Center Midfield" keep their central meaning
            rest = {
                "Center Defensive Midfield": "Defensive Midfield",
                "Center Attacking Midfield": "Attacking Midfield",
            }.get(rest, rest)
            return _DETAIL.get(rest)
    return _DETAIL.get(name)


def family(name):
    """Comparison family for a StatsBomb position name, or None."""
    return FAMILY.get(detailed_role(name))
