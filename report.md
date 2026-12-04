# CivicSweep frontend: work report

Living record of the frontend redesign and bug fixing. Update this file whenever an item is finished: move it from **To do** into **Done**, with the date and how it was checked.

Scope: `frontend/` only. Out of bounds by the brief: the backend API, the live-feed message handling in `App.tsx` (`handleWsMessage`), and the shapes in `types.ts`.

How to run the UI without the Python backend (dev only, never in a build):

```
npm --prefix frontend run dev:mock
```

Checks used throughout: `npm run build`, `npm test`, and the Browser pane at 1366×768, 1920×1080, 1024×768 (tablet) and 375×812 (phone).

---

## To do

### Frontend (actionable here)
- Nothing open. New findings go here.

### Questions for the team (behaviour works as built; needs a decision)
- [ ] **"Mark cleared" defaults to 0% waste left.** One press of C records a clean site checked by the operator. Should the field start empty so the operator must enter a reading?
- [ ] **The backend accepts a second decision on the same case** (e.g. reject after approve) with no check. The UI no longer shows stale buttons (#18), but two operators could still overwrite each other. A server-side check would need a backend change.

### Needs someone else / another environment
- [ ] **Run against the real Python backend.** It can't run on this machine (`fastapi` and `ortools` are not installed). Start the backend, then `npm --prefix frontend run dev` and repeat the checks in this file.
- [ ] **Evidence clips can't play in browsers.** `clip_buffer.mp4` is MPEG-4 Part 2 (`mp4v`). The Python pipeline should save H.264 (`avc1`). The UI already explains this and offers a download.
- [ ] **Live-feed toast wording** ("Cleanup verified", "Fleet routes recalculated", uppercase "CRITICAL" titles, "A · B" middle dots) is written inside `handleWsMessage`, which the brief says not to touch. Needs the brief owner's OK to change.

### Known limits (by design, recorded so nobody files them as bugs)
- **Medium severity amber (#D08A1A)** is below 3:1 contrast for graphics on white. Severity is always also given as a word and score; medium text uses #8A5A0B (AA).
- **Analytics chart colours** (ink vs steel) fail the palette checker's lightness/chroma rules because the brief mandates neutrals. They pass colour-blind and normal-vision separation, and the series also differ by filled vs hollow dots with direct labels.
- **No street map by default.** Public CARTO tiles now need an API key. The paper map is the default; set `VITE_TILE_URL` (and optionally `VITE_TILE_ATTRIBUTION`) to use a tile server.

---

## Done

### 3 Dec 2026: redesign ("Case file", light theme)
- Tokens in `src/index.css` (`@theme`): paper, surface, ink, ink-muted, rule, critical, medium, medium-ink, low, cleared, plate, steel; one 3px radius. Tailwind's default colours are switched off.
- Public Sans bundled via `@fontsource/public-sans` (works offline). Tabular figures everywhere. Nothing below 12px.
- **Command view:** case list (left, always visible), map (centre), case inspector (right). Tablet: inspector slides over the map. Phone: everything stacks.
- **Inspector:** lifecycle steps (Detected → Under review → Dispatched → Cleared), evidence (keyframes, clip, plate crop), plate correction, and a pinned decision bar. Shortcuts A / R / C / J / K / Esc, shown on the buttons.
- **Indian number plate** component: white, or yellow for commercial vehicles.
- **Critical alerts** persist in a banner until acknowledged; the marker pulses only while unacknowledged. Info/success toasts auto-dismiss.
- **Figures strip** split into "Live this shift" and "Benchmark, 8-zone simulation, not live".
- **Map:** paper fallback with grid, zones, routes, depot and cases. Truck 01 solid ink, Truck 02 dashed steel, labelled on the line. No ambient truck animation.
- **CCTV zones** as a camera table sorted by urgency. **Routing analytics** as a fixed-vs-dynamic dot comparison with a table view.
- Plain loading, empty and error copy throughout.
- **Dev-only mock backend** (`frontend/mock/mockBackend.ts`, `npm run dev:mock`), seeded from `outputs/stage2_incidents`, the camera seed and the benchmark file. It sends one new critical case 20 s after connecting. Checked: no mock code in `dist/`.
- Old components removed: `CommandHeader`, `IncidentQueue`, `IncidentInspector`, `FleetPanel`.
- Fixed during the first review: decision bar pushed off-screen, toasts covering the decision bar, zoom buttons peeking beside the tablet inspector, analytics axis rounding, "+33 pts" wrapping, clip error state.

### 3 Dec 2026: bug hunt, 13 bugs fixed
Each was checked again in the browser after the fix unless noted.

| # | Bug | Fix |
|---|---|---|
| 1 | Pressing A then R quickly sent both an approval and a rejection | A second press is blocked until the first request finishes (1 request confirmed) |
| 2 | 150% in "Mark cleared" was silently capped and saved as "100% waste left" | Only 0–100 accepted; inline error otherwise, nothing sent |
| 3 | Reject + "cancel the cleanup" showed the case as Cleared, 0% waste left | Shown as "Rejected, cleanup cancelled" in steps, list, decision bar and map |
| 4 | A clearance with no reading showed "0% waste left" | "Waste left was not recorded." |
| 5 | Clearing or re-optimising showed two toasts for one action | App's own toast skipped while the live feed is connected |
| 6 | Any plate text accepted, e.g. "KA04 MN 2231 JAR" | Warning before approval (approval still allowed) |
| 7 | Network failures said "Server said: Failed to fetch" | "no response from the server" |
| 8 | Failed first load showed "No cases yet" | "Cases can't load until the server responds." (covered by a unit test, see below) |
| 9 | "3 min ago" stopped updating between events | Ages refresh every 15 s |
| 10 | Phone: opening a case left the inspector off-screen | Scrolls to it |
| 11 | Opening a case panned the map even when it was on screen | Pans only when off-screen (not re-watched in the browser) |
| 12 | CCTV zones table scrolled sideways on phones | Columns fold; fits 375px |
| 13 | Map keyboard hint cut off on phones | Hidden on phones |

Tests: 13 → 16 (`caseStage`, cancelled-cleanup sorting, plate and waste-reading checks).

### 3 Dec 2026: follow-up fixes from this report's To do list

| # | Bug | Fix | Checked by |
|---|---|---|---|
| 14 | The same critical case could raise two alerts if the live feed repeated it | `addAlert` keeps one alert per case id; alerts without a case (failed actions) are never merged | Unit test `alerts.test.tsx` |
| 15 | Banner fell back to the raw feed title ("CRITICAL dump detected…") while the case was loading | Shows "New critical case <id>. Loading its details." | Unit test `alerts.test.tsx` |
| — | Failed first load had no test | Queue states (failed, empty, loading) covered | Unit test `alerts.test.tsx` |

Tests: 16 → 21.

### 3 Dec 2026: live feed and reduced motion

| # | Bug or check | Result | Checked by |
|---|---|---|---|
| 16 | After you acknowledged a critical alert, the feed repeating that case (e.g. after a reconnect) raised the banner again | Fixed. Acknowledging, "Acknowledge all" or opening the case marks it seen, and `addAlert` skips seen cases. Alerts without a case are unaffected | Unit test `alerts.test.tsx`; browser: acknowledge, repeat, drop and reconnect, repeat → no banner |
| — | Live feed dropping out and reconnecting | Works. Header reads "Live feed offline, retrying" with "as of HH:MM", reconnects in about 2.5 s, and data stays on screen. With the server stopped, actions show the error in the decision bar and Refresh shows the error bar | Browser, by stopping the mock server and with the `drop-feed` hook |
| — | Repeated critical case while unacknowledged | One alert only (#14 holds in the live app) | Browser, `repeat-critical` hook |
| — | Reduced motion | Works. The pulse becomes a static double ring; no element animates or transitions | Browser: the rule is present; its contents applied directly (the pane can't emulate the setting) give 0 animated elements |

Mock-only test hooks added to `frontend/mock/mockBackend.ts` (dev server only, never built):
- `POST /__mock/drop-feed` closes every live-feed socket, so the app goes offline and reconnects.
- `POST /__mock/repeat-critical` sends the newest open critical case again.

Tests: 21 → 22. Build clean.

### 3 Dec 2026: second bug hunt

| # | Bug | Fix | Checked by |
|---|---|---|---|
| 17 | A case rejected **without** "cancel the cleanup" said "The cleanup stays queued for the trucks" but offered no way to mark it cleared, so it stayed on the truck routes forever | Those cases now get the Mark cleared controls (and C), under the rejection note | Unit test `inspector.test.tsx`; browser: reject → C → "Cleared by operator" |
| 18 | After Refresh, the open case kept its old status: the list said Dispatched while the inspector still offered Approve/Reject | Refresh updates the open case from the fresh list (keeps its media links) | Browser: change made behind the UI, then Refresh |
| 19 | Changes made while the live feed was down never appeared after it reconnected (until a manual Refresh) | Reconnecting reloads everything | Browser: `drop-feed`, approve via the API during the gap → list and inspector show Dispatched with no click |
| 20 | Rejecting with "cancel the cleanup" left stale truck routes when the live feed was down (the verify response has no routes) | Routes are fetched after that action | Code path; the backend only re-plans on this action |
| 21 | Approving without touching the plate sent the OCR reading as an operator "correction" | Only a changed plate is sent (spaces, dashes and case ignored) | Unit test; browser: `corrected_plate` stays null |
| 22 | Two cases at one camera drew on exactly the same point; the lower one couldn't be seen or clicked (common in real use: the same spot gets dumped on again) | Markers and their stop numbers fan out in a row | Browser with the new `add-case` hook: two markers 22px apart, each opens its own case |
| 23 | If any one of routes, figures or benchmark failed to load, no cases loaded and the bar said the server was unreachable | Cases and cameras load on their own; the extras keep their last value | Browser: those three endpoints forced to fail → cases load, no error bar; incidents forced to fail → error bar |
| 24 | Opening a case from the banner, map or zones table while the queue was filtered left it missing from the list | The filter switches to All when the opened case is hidden (not when a decision moves it out) | Browser: Cleared filter, click a map marker → All, row highlighted |
| 25 | Closing the inspector (Esc or ×) dropped keyboard focus to the page | Focus returns to that case's row | Browser |
| 26 | An unreadable detection time printed "Detected " with nothing after it | "Detected at an unknown time"; list shows "Time unknown" | Unit test |
| 27 | Figures strip said "updating" permanently (read like a stuck load); with no benchmark it showed bare dashes | "updates live"; "Not run yet. See Routing analytics." | Browser |

Also checked with no problem found: shortcut keys typed in the waste-left field and the Checked-by select are ignored; J at the end of the list stays put; the analytics view with no benchmark; the zones table counts extra open cases per camera.

Mock changes (dev only):
- `verify` now matches `backend/app.py`: approving doesn't change the cleanup or the routes, and a corrected plate replaces `plate_text`. Before, the mock re-planned routes on every decision, which hid #20.
- New hook `POST /__mock/add-case?camera=CAM_01&tier=medium|low|critical` adds a second case at a camera.

Tests: 22 → 27. Build clean, no mock code in `dist/`.
