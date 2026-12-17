# Accessibility and layout audit of the web app

*Dilay Arkın, 16–17 December 2026. Branch `dilay/draft-final`.*

This audit checks the React app in `web/` against **WCAG 2.1 level AA**, the target set in
Progress Report II (week 13: "accessibility check (WCAG 2.1 AA)"). It also covers layout
problems found on the way, such as buttons hidden under other elements. The report lists
what was found, what was fixed and what is still open.

## 1. Method

| | |
|---|---|
| App | `web/` in demo mode (`npm run dev:demo`): the same screens as production, with the seed data in `web/src/data/seed.ts` |
| Automated checker | axe-core 4.14.1, rule sets `wcag2a`, `wcag2aa`, `wcag21a`, `wcag21aa`, `best-practice` |
| Browser | Chrome 158 (headless, driven by Playwright) |
| Themes | dark and light, both checked |
| Window sizes | 1440×900 for the automated run. 1090×590, 1280×800 and 1440×900 for layout, plus phones at 360 and 390 px wide |
| Screens (12) | Home, Watchlist, New map (conversation), New map (manual), Map (two maps), Dimensions (scope), Build, Gap report (two gap kinds), Draft map, Not found |
| Manual checks | Keyboard only (Tab / Shift+Tab / Enter / arrow keys on the map grid). Visible focus. Overlap between the floating assistant button and page actions, measured from element boxes |

Each fix was checked three ways:

1. axe was run again on all 12 screens in both themes.
2. Full-page screenshots were taken before and after. For fixes that should not change
   the look, the screenshots were compared pixel by pixel.
3. `npm run typecheck`, `npm run build` and the repository's end-to-end demo run
   (`npm run e2e`) were run, and all passed.

## 2. Results at a glance

Counts are the number of failing elements summed over the 12 screens × 2 themes.

| axe rule | WCAG | Impact | Before | After |
|---|---|---|---:|---:|
| `color-contrast` | 1.4.3 Contrast (Minimum) | serious | 133 | **2** |
| `label-content-name-mismatch` | 2.5.3 Label in Name | serious | 18 | **0** |
| `page-has-heading-one` | best practice (supports 1.3.1, 2.4.6) | moderate | 4 | **0** |
| `landmark-unique` | best practice (supports 1.3.1) | moderate | 4 | **0** |
| **Total** | | | **159** | **2** |

Keyboard use was already good before the audit. Every control could be reached with Tab,
the focus ring was visible, the map grid could be moved through with the arrow keys, and
each cell had an accessible name.

## 3. Findings and fixes

### 3.1 Layout: controls hidden or cut off (fixed 16 Dec)

| # | Problem | Where | Fix (commit) |
|---|---|---|---|
| L1 | The floating "Ask about this map" button sat exactly on top of **"Build the map"**, at every window size. The bar is fixed, so scrolling did not uncover it | Dimensions (scope) | The assistant button rises above the bar. The bar's height is measured, because it wraps on phones (*Keep the assistant button from covering "Build the map"*) |
| L2 | The value-kind selects ("A choice") stuck out of each card and over the next one. The page scrolled sideways by 31 px at 1280 px and 66 px at 1440 px | Dimensions (scope), Draft map | The grid column may shrink (`minmax(0, 1fr)`). In a narrow card the select wraps under the value's name (*Stop the value-kind selects from spilling out of the dimension cards*) |
| L3 | Gap labels did not fit in map cells on phones ("Unsure" showed as "Unsur") | Map, at 360–390 px | The label size follows the cell width (`min(12.5px, 26cqi)`). Desktop sizes are unchanged (*Fit the gap labels inside map cells on phones*) |
| L4 | The second axis select was cut to "Dete" instead of "Detection method" | Map, under 640 px | Below 640 px each axis select gets its own row (*Give each map axis select its own row on phones*) |

### 3.2 Contrast (WCAG 1.4.3), light theme (fixed 17 Dec)

| Element | Colours | Before | After |
|---|---|---:|---:|
| Meta text: dates, "N open gaps", "Draft", project names in lists (`--ink-3`) | #7a7b85 on #efeeea / #fbfbf9 / #ffffff | 3.61 / 4.05 / 4.20 | 4.61 / 5.17 / 5.35 |
| Paper count on mid-grey map cells (`--d4`) | #fbfbf9 on #7b7b7f | 4.06 | 4.62 |

Both tokens were darkened by the **smallest step** that passes 4.5:1 on every light
background: `--ink-3` became #6a6a73 and `--d4` became #727276. The dark theme sets its
own values and is pixel-identical before and after (*Darken two light-theme greys just
enough for WCAG AA contrast*).

### 3.3 Names and structure for assistive technology (fixed 17 Dec)

None of these change anything on screen. The before and after screenshots are
pixel-identical.

| Problem | WCAG | Fix (commit) |
|---|---|---|
| A gap cell shows "Likely gap", but its accessible name began "B2: Internal-state probing × Summarization. No papers. Gap, …". Voice-control users who say what they see could not reach it | 2.5.3 | The name now starts with the visible words: "Likely gap. B2: … No papers; likely still open." (*Start each gap cell's accessible name with the words it shows*) |
| `/new` and `/new/manual` had no `h1`. The big title was only a `<label>`, so screen-reader users had no heading to jump to | best practice | The label is wrapped in an `h1`. It is still the input's label (*Give the new-map pages a main heading*) |
| The map page had two unnamed side regions (`<aside>`): the sidebar and the panel beside the map | best practice | Named "Sidebar" and "Map details" (*Name the sidebar and the map's side panel for screen readers*) |

## 4. Known issues, not fixed yet

| # | Issue | Why it is open |
|---|---|---|
| K1 | White text on the red "mark" button in the **dark** theme is 3.09:1 (needs 4.5:1). Seen on Dimensions and Draft map | The red is the brand colour. Changing it needs a team decision |
| K2 | The floating assistant button can cover content at the right edge while scrolling: the last map column on phones, the "Strength" and "Feasibility" values in a gap report, and the Build page's progress notes. The page's last element is never covered, because the page has 96 px of bottom padding | Covering content while scrolling is not an AA failure under WCAG 2.1 (it is 2.4.11 in WCAG 2.2). Candidate fix: hide the button's label while scrolling, or reserve a right margin |
| K3 | In the new-map questions, the right-aligned "Continue" can sit under the assistant button at some window heights (for example 1090×590 and phones) | A fix that left-aligns the actions was tried and dropped to keep the current layout. Same root cause as K2 |
| K4 | The map caption says "4 red cells mark gaps" when 3 are shown. The 4th is a gap already closed by prior work (Math reasoning × Retrieval cross-check), drawn as a plain "0" | Content and logic question, not accessibility. `shownGaps` in `MapView.tsx` should skip closed gaps, or the closed cell should be marked |
| K5 | The same cell is "?" on the Build page and "0" / "—" on the Map page | Consistency issue. Needs a decision on how unchecked and implausible cells are drawn |
| K6 | On phones the Build page's step tabs run off the right edge ("Checking prior work") | Layout, phones only |

## 5. How to repeat the audit

1. Run `cd web && npm run dev:demo`.
2. In Chrome, install the **axe DevTools** extension. Open each screen in section 1 and
   run "Scan all of my page", once in each theme (the sun or moon button at the bottom
   of the sidebar).
3. For contrast, Chrome DevTools → Elements → pick the text → the colour swatch shows
   the ratio and whether it passes AA.
4. For keyboard use, put the mouse aside and go through each screen with Tab,
   Shift+Tab, Enter and the arrow keys. Check that the focus ring is always visible and
   that nothing is reachable only with the mouse.
