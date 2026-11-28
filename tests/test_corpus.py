from rag.corpus import slugify, split_sections, strip_math

EXTRACT = """Lead paragraph about lidar.

== History ==
Early work.

=== Military use ===
Rangefinders.

== See also ==
Radar

== Applications ==
Mapping and surveying.
"""


def test_split_sections_builds_heading_paths_and_drops_reference_sections():
    sections = split_sections(EXTRACT)
    assert [s.heading for s in sections] == [
        "Summary", "History", "History > Military use", "Applications",
    ]
    assert sections[0].text == "Lead paragraph about lidar."
    assert all("Radar" not in s.text for s in sections)


def test_strip_math_handles_nested_braces():
    text = "Area is {\\displaystyle \\pi r^{2}} for a circle."
    assert strip_math(text) == "Area is  for a circle."


def test_slugify():
    assert slugify("Coordinate-measuring machine") == "coordinate_measuring_machine"
    assert slugify("Hexagon AB") == "hexagon_ab"
