# Mini Legion Runner

A Windows companion for **Mini Legion in LDPlayer**. Repeat dungeons, track quest rewards, fish at the open pond, or stop a session on a timer. The runner reads the game screen and sends input to the selected emulator.

**[Download the current source ZIP](https://github.com/crashinz/mini-legion-runner/archive/refs/heads/codex/main.zip)** · [Start here](#first-run) · [Boss stops](#which-dungeons-can-stop-before-a-boss) · [Features](#what-else-can-it-do)

> **0.3.0rc58 · Experimental.** This download is self-contained source for the current version. No previous runner installation is required. You need Windows, LDPlayer and 64-bit Python with Tcl/Tk. Supervise your first run. Movement and warning detection can miss enemies or move too late.

## How the runner knows when to move on

**Mini Legion Runner watches the DG Goal boss menu.** A fixed macro might wait 60 seconds and click the next boss even if the fight is still going. If your party takes 90 seconds, the runner stays on that boss until it sees the skull beside its name.

1. **Find the first unfinished boss.** The runner reads DG Goal from the top, skips rows already marked with a skull and presses **Go** for the next fight. The game handles travel.
2. **Confirm the kill.** In the default **Visual skull detection** mode, the runner checks the current boss’s row for a 💀 **skull on two consecutive screen checks**. If the menu shifts or the row disappears, it searches for that same boss again.
3. **Follow the list.** Once the skull is confirmed, the runner checks for loot and looks for the row directly below the defeated boss. It scrolls when needed and rechecks the previous skull to keep its place.

Even with **Per-boss timers**, the timer only tells the runner when to check. **No confirmed skull means no advance to the next boss.** You can use this standard navigation with both **Clear mobs before boss** and **Avoid damage** switched off.

## Which dungeons can stop before a boss?

Enable **Clear mobs before boss** in the Dungeons panel. This setting starts **off**. It pauses travel at a clearing so trailing enemies can catch up, then automatically continues to the boss. To pause the entire runner yourself, press **F8**. **F9** ends the run.

Normal and Hero share the same settings for each map. These are the defaults on a fresh installation. Your saved overrides take priority.

| Dungeon | Built-in stops | Where the party waits | Goes straight to the boss |
|---|---:|---|---|
| **RageAbyss** | **4 of 4** | Automatic approach for Kaelthar, Zarcal, Saris and Ragmar the caller | None by default |
| **Snakebog** | **7 of 8** | Automatic for Sareal, Liora, Thalion, Eldrin, Vorgath and Algar the preyer. Vexis uses **(97, 26)**. | Korsen the immortal |
| **Dim Mine** | **5 of 7** | Elli Red **(52, 59)**, Marned **(47, 26)**, Maltag **(102, 22)**, Iron Arm **(158, 28)** and Sveed **(145, 51)** | Harrfka and Ed Van |
| **Moonclaw** | **2 of 7** | Grom Howl **(61, 51)** and Caluso **(106, 58)** | Duke Seal Kane, Deathvow, Garr, Kesytar and Rudy |
| **Labregan** | **Custom only** | Save a minimap position for each boss you want to stop before. | All four until configured |
| **Other catalog entries** | No mapped stops | The catalog can still supply a boss count for ordinary runs. | Standard Go navigation |

**Automatic stops** use a recorded encounter landmark and a default approach margin of 12 map cells. **Saved stops** use minimap X and Y coordinates. The runner can shift a blocked cell to adjacent walkable ground. These positions are estimates and can put the party within aggro range.

## First run

1. **Extract the ZIP.** Use a writable folder. Install [64-bit Python for Windows](https://www.python.org/downloads/windows/) with Tcl/Tk and the Python launcher if needed. The launcher supports Python 3.12–3.14.
2. **Open LDPlayer.** Enable local ADB debugging, restart LDPlayer if prompted, and open Mini Legion. Enter the dungeon and expand **DG Goal**.
3. **Double-click `Start.cmd`.** The first launch needs internet access. It creates a private Python environment in `.runner-env`, installs the runner libraries and checks the assets. Keep the window open.
4. **Check the connection.** Choose **Find devices**, select your emulator, then **Capture**. If the ADB field is empty, use **Browse** to locate LDPlayer’s `adb.exe`. If needed, use **Connect port** with your instance’s port.
5. **Choose your run.** Select **Dungeons → Dungeon boss catalog**, select the correct Normal or Hero entry and click **Use this roster**. Set **Dungeons** to **1** for your first run. Zero repeats until stopped.
6. **Choose options and press Start.** Leave **Visual skull detection** on. Enable the optional mob stop if your dungeon supports it. **Avoid damage** is a separate experiment and can stay off.

| Run controls | Dungeon and boss selection |
|---|---|
| [![Main window showing the optional mob-clearing checkbox, repeat count, timing controls and hotkeys](docs/runner.png)](docs/runner.png) | [![Moonclaw selected with Caluso highlighted in the boss list](docs/catalog.png)](docs/catalog.png) |

These screenshots show the rc58 interface in offline test mode. The three repeats in the example are optional. Select any image to enlarge it.

## Customize a stop

Open **Dungeon boss catalog**, choose the dungeon and boss, then click **Selected boss: optional fight / escape positions**. Use **Mob-clearing stop** at the bottom. The fight and escape controls above it handle movement during combat.

<img src="docs/stop.png" width="455" alt="Caluso’s stop editor with minimap coordinates 106 and 58 and Save stop, Skip stop and Automatic buttons">

- **Save stop** stores your minimap X and Y for that boss.
- **Skip stop** sends the party directly to that boss.
- **Automatic** removes your override and uses a recorded landmark when available. On maps without a landmark, enter the coordinates from the table again to restore a fixed stop.

### What happens during a run?

1. The runner reads DG Goal and selects the next boss in order. **Go** handles longer trips. Near a verified stop, the runner switches to joystick positioning.
2. At the stop, it hides DG Goal and watches for visible enemy health bars and the mob target display. The usual minimum wait is **8 seconds** with **5 seconds of uninterrupted quiet**. Caluso at **(106, 58)** uses **25 seconds** and **10 seconds of quiet** because a second pack can arrive late.
3. If the party is clear, the runner reopens DG Goal and presses **Go**. If the boss arrives early, the runner can switch to monitoring combat. An unreadable position may cause a retry or a skipped stop. A timeout never proves that enemies died.
4. A skull beside the expected boss confirms defeat. The runner checks the next row, recovers from scrolling and follows the reward and restart menus. Watch the first cycle to verify your layout and reward mode.

## What else can it do?

| Feature | How to use it |
|---|---|
| Boss timing | **Edit waits** sets a minimum and maximum per boss. Each encounter gets a fresh random wait. Both timing modes still check the skull. |
| Rewards | Shared chest and solo collection depend on the dungeon and party mode. Spending DG tickets for solo loot is optional under **More settings**. Leave it off to avoid spending tickets on chests. |
| Repeatable quests | Show a blue repeatable quest in the tracker. Choose **Repeatable quests** and set the number of completed rewards. Leave **Use Teleport** on or turn it off to walk. |
| Fishing | Open the pond, leave Raid unchecked and choose **Fishing**. Start with free attempts. Using owned bait is optional. The runner does not buy bait or switch ponds. |
| Session limits | **Dashboard & timer** accepts a duration or local clock time. Choose **Finish current** or **Stop immediately**, then **Save timer** for the next run. Pauses count toward the deadline. |
| Progress | Check active time, full-cycle averages, repeats per hour, recent runs and quest efficiency. Unreadable rewards stay unknown. |
| Avoid damage | Use **Setup → Avoidance → Preview** to inspect warning detection before enabling movement. A detected warning does not guarantee that the party escapes. |
| Calibration | Use **Setup** to check the boss panel, Go and skull icons, or teach a different restart sequence. |

<details>
<summary>View the dashboard and stop timer</summary>

![Dashboard with Current run, Quest efficiency and Recent runs tabs and timer settings](docs/dashboard.png)

</details>

## Troubleshooting

| Problem | First check |
|---|---|
| The app cannot see the game | Confirm local ADB, the device and port, then capture the screen again. |
| No stop before a boss | Select the named roster, enable clearing and check the table. Look for a saved skip, missing landmark, unreadable minimap or combat that already started. |
| Progress stalls | Expand DG Goal and clear overlapping dialogs. Check **More info** and use **F8** before changing the game screen. |
| The timer ran past its deadline | **Finish current** waits for the current task and rewards. Use **F9** to stop sending input. An input already sent may finish. |

Settings, logs and run history stay in `%APPDATA%\MiniLegionRunner`. Keep personal settings and captured game images out of public issues.

## Testing and development

Run `Start.cmd --self-test` to check the assets and imports, or `Start.cmd --smoke-test` to briefly open the interface without connecting to the emulator. From the project folder, run `.runner-env\Scripts\python.exe -m unittest discover -s tests -v` for offline tests.

The [recorded rc58 validation](VALIDATION.json) reports **985 of 991 tests passing**. Six warning-detection checks failed. Recorded replays cannot prove live movement or catches. The source launcher uses PyAV 19.0.2 for video decoding in place of the withdrawn 19.0.1 package in the historical build environment. The recorded results describe that original environment.

See the [detailed in-app guide](GUIDE.html) and [development notes](docs/development.md) for replay findings and build requirements. This is an unofficial project. Check the game's rules before using automation.
