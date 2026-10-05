# Mini Legion Runner

A Windows helper for repeating Mini Legion dungeons in LDPlayer.

## Run the app

Download the Windows ZIP from this private repository's Releases page. Extract the whole folder, then open **Mini Legion Runner.exe**. Keep the `_internal` folder beside the executable. Python is not required.

Enable local ADB debugging in LDPlayer. Open the dungeon with DG Goal expanded, select a dungeon from the catalog or enter its boss count, choose the number of repeats, and press **Start**.

**F8** pauses or resumes; **F9** stops. Visual skull detection is selected at launch. Per-boss timers support fresh random minimum/maximum waits and still verify the skull before advancing.

The runner follows the boss list in order, confirms defeated bosses by their skulls, recovers from missed scrolling, and uses the shared reward/restart menus. The reward chest's red **!** is recognized directly. Optional calibration controls are grouped under **Setup**. Use **Open guide** in the app for details.

**Avoid damage**, beside the dungeon count, enables experimental ground movement away from large red warning areas. It defaults off, so overleveled runs can ignore damage without extra avoidance checks. The enabled mode uses a live LDPlayer video feed, checks visible party positions with extra space for followers, and repeats ground clicks as needed. Snakebog Normal/Hero use the game's static walkable map, aligned to current scenery; unverified alignment sends no movement, and blocked cells reject a route. Other maps currently use visual ground estimates. It excludes the Auto buttons. **Setup → Avoidance → Preview** shows detection without moving. Full-party damage avoidance still needs supervised live validation; party positions, warning edges, and formation movement are estimates.

Scrolling recruitment text can temporarily overlap DG Goal. The runner can verify a partially obscured title using two distinct boss status rows, and keeps retrying unverified frames automatically. Dimmed menus and missing boss rows remain rejected.

Snakebog warning detection compares the current ground with its registered normal map colour. This includes Algar's orange-red warning on yellow terrain, which the earlier pink-only detector missed. A stale movement frame is explicitly logged and refreshed before input.

Map-based movement also requires a visible patch matching the ground reference at the destination, so a walkable cell underneath a character or spell is not enough. Large filled warnings clipped by excluded UI areas are checked by shape density as well as rectangular coverage. Diagnostic images now preserve the exact recognition frame as a lossless PNG for reproducible replay.

Settings and logs are saved locally in `%APPDATA%\MiniLegionRunner`. The app does not upload gameplay screenshots or account data. This repository includes small game UI recognition samples and cropped regression fixtures; raw recordings, full screenshots, emulator packages, personal settings, and local analysis files are excluded.

If the boss list shifts just before an encounter click, the runner automatically finds and verifies the same boss again, up to three retries. If it remains uncertain, it waits and repeats verification at the same stage until the screen becomes usable or you stop it. F8 still pauses manually. Resolution or screen-shape changes require calibration.

While avoidance is enabled, `runner.log` includes periodic detection/timing checks and a per-boss summary of actual ground taps. `avoidance-debug/boss-N` holds up to 120 local snapshots and matching JSON records per boss slot, sampled at most twice per second and overwritten in rotation. They include timestamps, detection state, map alignment, frame gaps, and taps sent. Snapshot compression runs off the movement thread. These files remain on your computer; they are not uploaded.

Map recognition uses a recently verified location to search more detailed nearby scenery, with fresh scenery tracking and the same geometry checks on every frame. Map-verified points are tracked in both directions; poor matches are rejected, and absolute map matching refreshes at least every two seconds. This reduces repeated processing during short warning windows. The location hint expires after three seconds without a successful match and resets for each fight. Faint red fill on yellow ground can be recognized before strong fill; gold fire and ordinary dark shadows are excluded.

After ground taps, the runner checks for camera movement toward the target on two subsequent frames. The log reports observed movement or an unverified result after three seconds. This cannot verify movement when the camera is clamped at a map edge, and it never treats sent taps or a vanished warning as proof of full-party escape. DG Goal remains open for skull verification. Thalion's saved fight did not show a clearly identifiable ground warning, so its avoidance remains unverified.

Warning processing skips excluded HUD pixels while retaining filter padding. During a warning, the planner briefly prefers the existing escape direction to reduce reversals; every destination still needs fresh ground, route and clearance checks.

## Develop and build

Python 3.12 is used for development. From PowerShell, run `./build.ps1` to create a virtual environment if needed, install dependencies, run the regression suite, and build the Windows folder in `dist/Mini Legion Runner`.

Run tests directly with `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.

The GUI can be checked with `--smoke-test`. Set `MINILEGION_DATA` to a temporary directory when testing alongside an existing installation so its settings and logs stay separate.
