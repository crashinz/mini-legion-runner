# Mini Legion Runner

A Windows helper for repeating Mini Legion dungeons and repeatable quests in LDPlayer.

## Repeatable quests

Choose **Activity → Repeatable quests**, set **Completed repeats**, and press **Start** while one blue quest ending in **(Repeat)** is visible in the world tracker. Zero repeats continues until Stop. This mode has its own count and preserves dungeon settings.

The runner follows that quest, clicks its **Teleport** prompt when shown, waits for the objective to turn green, returns to the NPC (including Teleport), selects the matching quest, presses **Complete**, confirms rewards, and accepts it again. The final requested reward ends the run before accepting another quest. Only verified reward screens advance the count. F8 pauses; F9 stops. Dungeon avoidance is not used in quest mode.

The name is matched from the visible blue text rather than a hardcoded Bug Clean name. Keep the repeatable quest visible and readable; clipped titles, different UI layouts or unexpected dialogs may require a manual correction. Unknown screens are left alone. If progress stalls, the runner retries the same quest route after the selected interval. It does not choose main quests or buy teleport items.

The supplied Bug Clean recording and a live read-only tracker screenshot were used for recognition checks. Offline replay can verify decisions against recorded menus; it cannot prove movement or quest completion in a live run. Start with **1 completed repeat** for the supervised test.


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

After ground taps, the runner checks for camera movement toward the target on two subsequent frames. The log reports observed movement or an unverified result after three seconds. This cannot verify movement when the camera is clamped at a map edge, and it never treats sent taps or a vanished warning as proof of full-party escape. DG Goal reopens for skull verification. The later full-run log detected Thalion warnings and sent six ground taps; Korsen had no detections. Neither result establishes full-party avoidance.

Warning processing skips excluded HUD pixels while retaining filter padding. During a warning, the planner briefly prefers the existing escape direction to reduce reversals; every destination still needs fresh ground, route and clearance checks.

With avoidance enabled on Snakebog, the runner records map positions during the Go approach. At the first detected warning it selects a retreat about three seconds before arrival, considering farther-back positions if that destination remains too close to danger. It follows visible, walkable portions of the recorded route, continues brief follower-gathering clicks even with a stationary camera, and returns toward the arrival position after the warning window. Short or uncertain approaches retain automatic escape planning. This is experimental; a recorded route does not prove party clearance.

Dungeon boss catalog now lets you select an individual boss and open optional fight / escape positions. These override the learned Go route only when both positions are saved and enabled. Capture that boss area, pick clear ground for each position in the preview, and save. They are saved automatically in local settings, persist across app restarts and dungeon changes, and use map coordinates shared between Snakebog Normal and Hero. Disabling an override keeps the saved points. Other maps need navigation assets before accurate coordinate support is enabled. Clear or disable the override to return to automatic Go-route retreat.

The catalog also shows candidate warning definitions from the game configuration (196 cast definitions). Matches use internal boss numbering, which can differ from DG Goal order; server skill assignments and on-screen recognition remain unverified. Unmatched entries do not mean a boss has no warning. Large enclosed red outlines can be recognized before fill; broken or obscured outlines remain a limitation. The saved full-run replay did not show earlier detections from the new outline test.

A separate warning scanner checks the live video while a background worker refreshes map registration. Completed analysis has its own consumption cursor, so reading newer raw video does not discard a pending warning. Registered samples expire after 450 milliseconds; movement still has its separate freshness checks. Confirmed warning geometry persists through flash-off for up to 1.2 seconds, reprojected into a freshly verified camera view. This retention does not delay the first response. The log reports actual scan rate and confirmed-frame counts. More frequent sampling does not guarantee recognition of broken or obscured outlines.

During Dodge mode the runner recognizes the top boss health display by its dragon frame, percentage symbol and bar borders. Small red strips and friendly pet health bars are not combat evidence. DG Goal hides while that display is visible and reopens after 1.5 seconds without it. After each dodge input, reopening is blocked for three seconds, allowing movement away from the boss without immediately covering the floor. Encounter history survives temporary panel toggles and resets at the next verified Go click. A missed boss display cannot keep the list closed indefinitely. Two skull checks are still required before advancing. Detected warnings also defer panel changes. Only recognized controls on a verified dungeon screen are clicked; Preview does not hide the list.

The fast warning scanner now compares against a recent verified map reference, tracking scenery into each new video frame. It rejects stale or uncertain tracking, and logs how many frames had valid map comparison. Smaller early red patches must preserve the floor colour proportions to distinguish them from orange actors and fire. The saved Algar replay detects the warning about 1.4 seconds earlier; live full-party escape is still unverified.

Reverse-route movement checks intermediate points between recorded approach samples. When the preferred route has no visible ground click, a currently verified automatic escape remains available and can continue through flash-off phases. No visible click point means the route is offscreen or covered; it does not imply that the game added a barrier.

Character health evidence reads only your bottom-left health percentage. It logs confirmed drops, including drops without a matched warning, and records before/minimum/last health around detected warnings. Two matching readings are required; unclear digits are unknown. A drop does not identify its damage source. Unchanged health is not a successful dodge: healing and missed samples can conceal damage, and the other four characters are not measured. These checks do not resolve late or missed warning reactions.

## Develop and build

Candidate 0.3.0rc2 fixes DG Goal staying closed after a defeated boss when red objects remain on screen. It retains the 0.3.0rc1 warning detector, and shows the running version in the window title and startup log. Installing a candidate does not change an already-running older process; reopen the app to load it.

Test candidate 0.3.0rc1 prepares the learned Go retreat before danger, checks mapped candidate routes with array operations, and moves map matching off the input-planning thread. It logs the first confirmed warning relative to both Go and the first observed boss health display, allowing the proposed 25-second first-cast timing to be measured. The configuration's 25-second cooldown is not assumed to be the delay before the first cast; elapsed time alone never triggers movement.

The candidate adds a separate check for small exposed red floor patches, including portions of cones covered by actors. These patches need repeated, consistent evidence in map coordinates to reject short spinning attack effects. A confirmed warning touching DG Goal also extends a bounded danger estimate behind the panel: a visible sliver cannot establish that the hidden area is safe. That estimate never makes the panel clickable and does not claim to reconstruct the exact warning shape. Recognition and simulated movement attempts remain separate from timely full-party escape; see `VALIDATION.json` for recording results and remaining failures.

The developer-only `replay_reactions.py` exercises the scanner, guards, planner and input dispatch against recordings at playback speed. Its device records simulated taps and cannot connect to ADB. It does not simulate movement response or prove damage avoidance. The original-recording early-response gate passed all 12 warning trials across three repeats; worst-case onset-to-dispatch bounds ranged from 0.401 to 0.496 seconds. Live Android latency, actual movement and full-party clearance still require a supervised test.

The candidate tracks expanding red rims against registered scenery before they become solid. Stationary target rings do not qualify. A short arc centred on the configured character needs actual expansion, a strengthening red arc and a stable centre. The red colour check rejects the gold healing dome seen in the recording. These checks supplement sector/rectangle/fill recognition; they do not establish coverage of every boss or shape.

Floor and fragment analysis runs in a separate bounded worker so it cannot delay rim tracking. Its results are reprojected with the current camera and expire after 0.3 seconds. Geometry is cached, but terrain and HUD controls must still pass fresh checks before each input. The original recordings were scanned at about 14 checks per second. Hidden overlays are not drawn, and automatic movement avoids a duplicate route search.

The full Snakebog recording produced movement attempts for all seven bosses with clearly visible warnings, with no additional warning episodes outside the reviewed warning windows. Korsen remains visually inconclusive. That recording keeps DG Goal open, and some early warning pixels are hidden; it does not establish a half-second response for every boss. Use one supervised Snakebog (Hero) run with **Avoid damage** checked for live validation. The game preview can stay hidden.

`reaction_benchmark.py` repeats all three original recordings with manually inspected first-visible onset intervals. It fails on a missed episode, a response over 0.5 seconds from the earliest onset bound, an unexpected movement attempt, or a worker error. This is stricter than timing from the detector's own confirmation. Earlier thumbnail-based onset estimates were too late; current intervals are recorded in the benchmark and `VALIDATION.json`. Run it with `.\.venv\Scripts\python.exe reaction_benchmark.py "PATH_TO_RECORDINGS" --output test-output/reaction-gate --repeats 3`. It does not spend dungeon entries. Passing is evidence for a limited supervised test, not a guarantee of live evasion.

In the inspected game client, orange countdown bars show an icon and seconds for eligible player/party casts, not monster casts. Boss skill-name announcements use larger pink-red text; party skill names use class colours. The boss announcement path is restricted to some instant skills, so it is not a verified early Snakebog warning cue. Options → DMG can hide floating damage numbers. SFX controls audio; this game's visible Options screen does not expose a working party-spell-effect filter.

Python 3.12 is used for development. From PowerShell, run `./build.ps1` to create a virtual environment if needed, install dependencies, run the regression suite, and build the Windows folder in `dist/Mini Legion Runner`.

Run tests directly with `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.

The GUI can be checked with `--smoke-test`. Set `MINILEGION_DATA` to a temporary directory when testing alongside an existing installation so its settings and logs stay separate.

Candidate 0.3.0rc5 fixes matching the same repeatable quest between the tracker and native NPC menu. A run can resume from a single visible blue Repeat link in the NPC list. Teleport uses faster raw screenshots and acts on the first fresh frame containing both its word and orb, after the runner has selected the quest route. Menu selections still require two agreeing screens; Pause, Stop, and frame-age checks remain active. Action logs include capture time.


## Dashboard, timers and quest efficiency

**Dashboard & timer** shows completed runs, elapsed/active time, current action, average full-cycle time, repeats per hour, and calculated quest reputation. The main window keeps a compact live summary. Recent runs and quest totals are stored locally in `run-history.json` beside the settings.

Choose a duration or a 24-hour local clock time, then **Save timer**. Settings apply to the next run. A clock time already passed means tomorrow, and timers include pauses. **Finish current** allows the current quest/dungeon to finish and claims rewards before stopping; it can extend past the deadline while progress is blocked. **Stop immediately** prevents further input once the limit is checked, including while paused; an Android command already in flight can finish. F9 always remains an immediate manual stop.

Quest efficiency groups runs by the recognized blue Repeat title. Select a saved quest to view its captured title, give it a readable name, and see its last known reward amounts. Each turn-in's reputation, bound gold, and Training Camp Blue Crystals are read from the GRATZ reward icons and their quantities. Two agreeing readings are required before a number is used. Missing, unfamiliar or obscured rewards stay unknown; earlier amounts are not reused. Counts update after the reward screen closes and the turn-in is verified. This excludes combat loot and changes to account balances.

Average cycle, repeats/hour and rep/hour use intervals between consecutive verified turn-ins, excluding manual pauses. The first turn-in of each session contributes to completed/rep totals but not cycle timing, since the runner might start partway through a quest. Rates include travel, menus and recovery delays. Compare like-for-like conditions; these rates do not measure XP or predict another character's results. Quest totals persist across restarts, and the last 100 session summaries are retained. Abrupt termination may omit the final session summary, but each confirmed turn-in is saved immediately.

Version 0.3.0rc8 reads quest rewards automatically, including different quantities on later quests. The last successfully read amounts are saved per quest; historical totals remain unchanged. Recognition was checked against the supplied Bug Clean reward recording and synthetic quantity/layout variations. Unfamiliar icons or unsupported quantity formats (such as abbreviated numbers) remain unknown, while quest repetition continues.

For repeatable quests, **Use Teleport** is checked by default beside Completed repeats. Uncheck it before starting to walk to the objective and back to the NPC, ignoring Teleport prompts even when visible. The choice is saved across restarts.

Version 0.3.0rc10 recognizes repeatable quest titles that wrap across tracker lines, including a closing parenthesis or the complete (Repeat) marker on the next line. Objective readiness is checked below the full title, and the reconstructed name is matched to the NPC quest list.

Version 0.3.0rc11 uses a bundled, video-only scrcpy helper for a direct local LDPlayer feed, with automatic fallback to screenrecord or screenshots. In controlled ordinary-ground tests, the first visible camera movement after the same double-tap action arrived in about 0.19 seconds instead of 0.64 seconds. This reduces capture delay; it does not measure boss warning onset or prove a successful dodge. The helper is pinned and integrity-checked, and its license and source are included in assets/capture.

Automatic retreat destinations now stay in map coordinates throughout a warning, including follower gathering. They are reprojected as the camera moves and rechecked against current terrain, visible ground and estimated party clearance. Growing danger or an obstructed route can still require a new destination. Diagnostics record the map destination and whether it changed. This removes the two-second direction-preference timeout. Sareal tank clearance, Korsen follower outcomes and reliable Algar escape still need a supervised dungeon test.

Version 0.3.0rc12 defaults mapped Snakebog avoidance to short joystick drags. Setup → Avoidance → Movement during avoidance can restore Ground taps. Each drag requires both visible joystick rings, a fresh frame, and a verified straight walkable route; it lasts at most 300 ms, with Pause/Stop checked before and after. Other maps retain ground taps. This choice does not turn avoidance on by itself.

In an ordinary-enemy test, a ground double tap selected the enemy without observed camera movement; a 600 ms joystick test produced visible camera movement about 0.28 seconds after dispatch. This says nothing about selecting your own five characters. Production gestures are shorter than that test. Recording replays still failed the consistent 0.5-second reaction target (roughly 0.46–0.78 seconds from the conservative warning onset to first simulated input across these trials). Reliable early detection and full-party clearance remain unresolved; another limited dungeon entry is not needed to run the offline checks.

Warning diagnostics now sample up to ten times per second while warning states are active, subject to the bounded disk queue. Actual input events take priority, and logs distinguish joystick drags from ground taps with capture and dispatch timestamps. These snapshots can still miss brief flashes; they do not replace a full video.

Version 0.3.0rc13 evaluates the current warning before an optional DG Goal toggle. Combat panel changes are verified on subsequent video frames instead of blocking for a PNG screenshot. The scanner retains recent warning geometry in map coordinates across panel changes, discards samples from the old layout, and excludes the newly visible HUD from projected evidence.

Direct capture now decodes complete scrcpy 5 video packets without waiting for the next H264 picture boundary. Encoder timestamps, calibrated against Android uptime when available, expose source delay in freshness checks and the log. If calibration is unavailable, the log explicitly reports that initial delay is unknown; relative timestamps still detect accumulating backlog. A read-only live check decoded 319 frames with no fallback. No movement commands or dungeon entries were used for that check.

The October 6 recording independently showed Vexis movement after damage and Algar movement too late to clear the warning. The new Vexis/Algar replay cases use a verified viewport transform. Across three repeats each, simulated first input occurred 0.35–0.63 seconds after the inspected first-visible onset interval, with no missed episodes, unexpected inputs, worker errors or guard failures. Four of six trials failed the conservative 0.5-second gate. These replays exclude live capture and Android movement response; reliable early full-party escape remains unverified. The update fixes panel interruptions and frame handling, and does not claim first-frame detection.
