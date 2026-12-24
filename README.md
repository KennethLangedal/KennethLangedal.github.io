# Yatzy with friends

The original solitaire games and solver remain available at `/yatzy/`, `/maxi/`, and `/yahtzee/`. Online games for 2–5 players live at `/multiplayer/` and reuse the original scoring rules, including Maxi roll banking and the Yahtzee joker rule.

Multiplayer uses the original game's stylesheet, full-height score sheet, animated cube dice, Keep tags, roll chips, and tap-to-score interaction. Your score is in the left player column, followed by the other players in join order. In group games, scroll the sheet sideways on a narrow screen to see every player; category names stay visible. The lobby defaults to Maxi Yatzy and two players.

## Run locally

Install Node.js 22 or later, then run:

```sh
npm start
```

Open http://localhost:3000/multiplayer/, enter your name, choose 2–5 players, and create a room. Send the same invite link to your friends. The game starts automatically when all selected seats are filled; moves are disabled while waiting. The creator plays first, followed by the others in join order, cycling back to the creator. Each player rolls up to three times (plus their own banked rolls in Maxi), keeps dice, and chooses a category. Scores and dice update live on every screen. A zero is a valid score. The game finishes when everyone has filled their sheet, and joint winners are shown for ties. The room creator can select **Play again** to start a fresh game with the same players, variant, and invite link. To change variants or player counts, select **New room**.

If `npm` is unavailable but Node.js is installed, run `node server/index.js` instead. There are no packages to install.

For two devices on the same Wi-Fi, open the server computer's LAN address (for example `http://192.168.1.20:3000/multiplayer/`) on both devices instead of localhost. Allow inbound TCP port 3000 on your computer's firewall if needed. Invite links use the address you opened. A localhost link only works on your own computer.

## Play over the internet

GitHub Pages only serves static files, so it cannot run the multiplayer server. Deploy **this repository as a Node web service**, then all players open that service's HTTPS address. The personal homepage and the original games can also be served by that service. There is no database, account system, or npm dependency for multiplayer. Only the EV Robot may contact the solver service, and only on a machine without the table described under [Robots](#robots).

Use these settings on a Node-capable host:

- Runtime: Node.js 22 or later.
- Build command: none (or `npm install` if required by your host).
- Start command: `npm start`.
- Port: the server reads the host's `PORT` environment variable, defaulting to 3000.
- Instances: exactly **one**, because rooms live in memory.
- Enable HTTPS and streaming responses. A reverse proxy must allow long-running `/api/rooms/*/events` requests, disable buffering, and use a read timeout above 20 seconds. The server sends a heartbeat every 20 seconds.

After deployment, replace the `/multiplayer/` links on the GitHub Pages homepage and solo game with the deployed service's full HTTPS multiplayer URL if you want to keep the original site on GitHub Pages. The multiplayer page and its API must run on the same origin; uploading these files to GitHub Pages alone does not enable multiplayer. Do not point invites at GitHub Pages.

## Sessions and limits

- Share the room link only with your friends. Anyone holding the link can claim an empty seat before they join. Full rooms reject additional players.
- Player credentials are random, saved in the browser's local storage, and excluded from invite links and shared game state. Refreshing or reconnecting in the same browser restores the seat. Clearing browser storage loses that seat. Use separate browser profiles or devices to test multiple players; tabs in the same profile share the saved seat.
- The server owns dice generation, turn order, scoring, and action revisions. It rejects out-of-turn, stale, and illegal moves.
- A dropped connection disables controls and reconnects automatically. Other players can continue until it is the disconnected player's turn. Rooms are removed after 24 hours without a move or join; a server restart or sleeping host also loses rooms. There is no durable save or automatic seat replacement.
- The server caps rooms, streams per room, request size, and mutation requests per IP. For a public high-traffic service, add infrastructure rate limiting and persistent shared storage before scaling. Avoid logging event-stream query strings, which contain player credentials.

## Robots

Maxi Yatzy rooms can include robots, chosen in the lobby.

| Robot | Plays for | How |
| --- | --- | --- |
| TURID da DESTROYER | Finishing first | Values each way of ending the turn by the probability of winning from there, then solves the turn exactly. The last three turns are searched completely. |
| EV Robot | Most points | The solved game: every move has the highest possible expected final score (496.63 on average). |
| CaROLINa v2, TURID, CaROLINa | Finishing first | Older neural networks. |

The names are acronyms in the style of BERT:

- **TURID da DESTROYER**: Target-Uncertainty Representations from Iterative Dynamic-programming, distribution-aware, with Deep Exact Search over Turns and Rolls, Outplaying Your Every Response. Its id in the API and the tools is `maxwin`.
- **TURID**: Target-Uncertainty Representations from Iterative Dynamic-programming.
- **CaROLINa**: Context-Aware Residual Opponent Lookahead Inference Network Architecture.

Win rate of one robot whose opponents all play the EV Robot's strategy:

| Players | Fair share | TURID da DESTROYER | CaROLINa v2 | TURID | CaROLINa |
| --- | --- | --- | --- | --- | --- |
| 2 | 50.0% | **53.4%** ±0.3 | 50.3% ±1.3 | 49.3% ±1.6 | 36.4% ±1.3 |
| 3 | 33.3% | **37.2%** ±0.3 | 33.7% ±1.4 | 31.5% ±1.9 | 24.5% ±1.4 |
| 4 | 25.0% | **28.6%** ±0.3 | 25.1% ±1.5 | 25.2% ±1.5 | 19.3% ±1.1 |
| 5 | 20.0% | **23.9%** ±0.3 | 19.2% ±1.3 | 18.7% ±1.2 | 15.0% ±1.1 |

The ± figures are 95% intervals. Dice decide most of a game, so a few points above a fair share is a large edge here. TURID da DESTROYER assumes its opponents play for points; it is close to optimal, not proven optimal. Only the EV Robot's strategy is exact.

### The table

Both the EV Robot and TURID da DESTROYER use a table with the exact expected score of all 713,572,352 reachable score sheets. Build it once per machine:

```sh
npm run build:tables
```

This takes several minutes and 2.7 GB of disk. The file goes to `%LOCALAPPDATA%\yatzy-tables` on Windows and `~/.local/share/yatzy-tables` elsewhere, outside the project so that it is not synced or committed. Set `YATZY_TABLES` to use another folder. Restart the server afterwards.

Without the table, the EV Robot asks the solver service, which gives the same moves. If that fails too, it plays from estimates and logs a warning. TURID da DESTROYER plays from estimates, which costs it roughly a third of its edge with two players.

To compare robots yourself, run for example `node tools/benchmark_bots.js maxwin ev --players 3 --games 1000`.

## How multiplayer works

The original solo game's robot and expected-value hints call a separate solver configured in `shared/config.js`. Multiplayer calls that service only for the EV Robot, and only when the local table is missing. The browser and multiplayer server both reuse `shared/rules.js` for the existing variants.

`server/game.js` owns each room's dice, turns, and score sheets. `server/index.js` accepts player actions and broadcasts the resulting state over Server-Sent Events. `multiplayer/client.js` displays that state and sends roll, hold, and scoring requests; players cannot submit their own dice values or scores.

## Verify

```sh
npm test
```

Alternatively, run `node --test` directly.

The check of the solved-game table is skipped until the table has been built. Tests cover server-authoritative turns, scoring, complete games with 2–5 players in every variant, waiting and full rooms, Maxi roll banking, token isolation, invalid requests, seat restoration, and live state delivery to all five players. For a manual check, use separate browser profiles, create and join a room, keep a die, roll, score, refresh, and temporarily disconnect one browser.
