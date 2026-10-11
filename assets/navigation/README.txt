Snakebog static navigation reference (Normal and Hero, map resource 2002)

snakebog.npz contains the decoded 117 x 73 walkability grid, world dimensions
7000 x 4343, cell size 60 x 60, and 24,000 SIFT scenery feature points/descriptors.
It contains no account state or gameplay screenshots. The reference is bundled;
the runner does not download map assets at runtime.
snakebog-colour.webp is the static map artwork resized to 3500 x 2172. It lets
warning detection compare the current ground colour against its normal colour,
including orange-red warnings on yellow terrain. It contains no player imagery.

Source: the installed client MapBgLayer.ts, ThingUtils.ts, MapTile.ts and the
public game assets that those modules load:
https://yx-res.tdynast.com/azeroth_res/remote_res_haiwai/config/2002.bin
https://yx-res.tdynast.com/azeroth_res/remote_res_haiwai/map/2002/r1_c1.jpg
(tile rows 1-9, columns 1-14; 512 pixels per tile)

Version-8 grid data uses little-endian fields and run-length (uint16 state,
uint8 repetition count) pairs. Terrain is (state >> 1) & 127; values below
ROADTYPE.HINDER (6) are statically walkable. The array has 2,645 walkable cells.
Coordinates are map pixels from the top-left; the client uses negative Y in
world space and converts abs(Y) to the grid row.

Reference generation: assemble tiles at their map coordinates, crop to world
dimensions, convert to grayscale, resize by 0.5, then SIFT_create with
nfeatures=24000 and contrastThreshold=.035. Multiply extracted point positions
by two; store descriptors as uint8, loading as float32 for FLANN matching.

Camera registration is recomputed on each planned movement, without process
memory, network interception, or injected game code. A weak or missing fit is
not reused. These are static obstacles: runtime gates, actors, warning areas,
and party formation are not encoded in this reference.


0.3.0rc14 adds map resources 2001 (RageAbyss) and 2003 (Dim Mine).
Normal and Hero variants share these references. World dimensions: 7500x4000
and 12237x5788; grids 67x126 and 97x204 with 2066 and 3842 walkable cells.
The same public asset URL scheme and decoder are used. build_navigation.py
rebuilds these developer assets; no network access is needed at runtime.
Their reference SIFT threshold is .012 to retain low-contrast scenery.

coordinate-digits.npz contains small normalized monochrome glyph masks from
manually annotated minimap labels (digits, parentheses, comma). No account
identity or screenshots are stored in it. Parsing requires every glyph to
match, correct punctuation, initial temporal agreement, plausible subsequent
movement, and a current registered walkable position. Labels map to the
centres of 60x60 logic cells, as defined by the inspected ThingUtils client.

boss-landmarks.json contains manually read encounter coordinates from the
October 6 Snakebog, Dim Mine and RageAbyss recordings. They are approximate
party positions, not exact boss spawn positions or guaranteed aggro bounds.

Moonclaw and Labregan references
------------------------------
MapConfig.txt identifies Normal/Hero f1004/S_f1004 as map resource 2004 and
f1005/S_f1005 as resource 2005. Realm variants are not mapped by this change.
The existing builder validates version-8 run-length grids, cell counts, and
every 512x512 source tile before assembling these bundled references.

moonclaw.npz: world 7879x5385; grid 90x132; 2104 walkable cells;
22089 SIFT features. Its colour reference is 3940x2692, from 176 tiles.
labregan.npz: world 8000x4914; grid 82x134; 4007 walkable cells;
22129 SIFT features. Its colour reference is 4000x2457, from 160 tiles.
Both use cell size 60x60, half-size artwork, nfeatures=24000 and SIFT
contrastThreshold=.012, with the existing uint8 descriptor storage.

Config SHA-256 (public config/2004.bin and config/2005.bin):
2004: 4eff23b4e1848b5633fd0c45d5a767e522d00e61b48d86d8fe3b6ff97be681c6
2005: 166350a6bc6ee5b39db1b6f03edbb2af5dd3ea9eb7d75367e5a3adb882161eb9
Source URLs use the same public base above and map/2004 or map/2005.
The builder retains per-tile hashes in its local build manifests.

Recorded scenery fixtures verify registration against independently visible
minimap coordinates after measured fixed-HUD viewport calibration. The maps
do not establish warning recognition, successful movement, follower clearance,
or tested whole-dungeon avoidance. They contain static client scenery only.
