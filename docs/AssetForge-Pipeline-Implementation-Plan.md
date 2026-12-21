# Assisted 3-Sweep pipeline (image to accepted 3D parts)

Implementation plan for [AssetForge-3-Sweep-Pipeline.md](AssetForge-3-Sweep-Pipeline.md), up to but not including texture, LODs, colliders and export. Branch: `pipeline-search-implementation`.

## Progress

- [x] Phase 1: Foundations (model, data, fixtures), done 2026-12-18
- [x] Phase 2: Stroke inference for straight parts, done 2026-12-18
- [x] Phase 3: Part proposals, done 2026-12-18
- [x] Phase 4: Draft in the app (first visible milestone), done 2026-12-18
- [x] Phase 5: Review and correction, done 2026-12-18
- [x] Phase 6: Assemblies (curved axes, joins, selective rebuild, locks), done 2026-12-18
- [x] Phase 6b: Pinned join drag, done 2026-12-18
- [x] Rigid surface attachments for joins, done 2026-12-18
- [ ] Phase 7: Relations (FR18) and surface anchors

## Why one plan with seven phases

The stages share one data model (part IDs, part masks, candidates). Splitting into separate plans would duplicate those decisions. Instead each phase below is a self-contained step that leaves the test suite green and can be reviewed and committed by a team member on `pipeline-search-implementation` (AI agents do not commit, per the agent rules). The app gains visible automatic 3D generation at Phase 4; later phases widen what it can handle. Phase 6b sits between 6 and 7: it finishes join editing before relations are added.

## Checkpoint after every phase

At the end of each phase the agent stops and does not start the next phase until the user says so. It never runs `git commit` or `git push`. The checkpoint message in chat contains:

1. **What was added**: new and changed files, the main functions and classes, and any behavior that changed for existing features.
2. **Test result**: the `python -m pytest` summary from `.venv` (passed, skipped, failed), plus any new test files.
3. **How to check it in the app**: numbered steps with the exact command, sample image, buttons and keys, and what the user should see. Each phase's "Checkpoint" section below lists these steps.
4. **Known limits**: anything that works only on synthetic images or is deferred to a later phase.
5. **Suggested commit message**: subject line in the repository's style (imperative, sentence case, requirement ID in parentheses where one applies), followed by a short bullet body. The user reviews and commits it.

Before sending the checkpoint message, the agent marks the phase as done in both plan copies:
- **This file**: tick the phase in the Progress list (`- [ ]` becomes `- [x]`) and add the date, for example `- [x] Phase 1: Foundations (model, data, fixtures), done 2026-12-20`.
- **The Cursor plan** (`assisted_3-sweep_pipeline` in the agent's plans folder): set the phase's to-dos, including its checkpoint to-do, to `completed`.

The checkpoint message says that both copies were updated. The change to this file is part of the suggested commit.

## Scope

In scope: Figure 1 of [AssetForge-3-Sweep-Pipeline.md](AssetForge-3-Sweep-Pipeline.md) from "Open image" through the review loop (A to G), plus the "Place and edit" row: stable IDs, selective rebuild, locks, joins, surface anchors and FR18 relations.

Out of scope (later plans): texture changes (full-resolution UV mapping, plain back color, hidden-surface preview), LODs, colliders, export, Unity manifest and prefab, physical size and pivots, FR17 free-form profiles, FR19 mesh union, FR20 plugin, perspective camera, the artist-time pilot study.

## Architecture

The 3-Sweep core stays unchanged: every proposal ends as the same `PartSpec` fields a hand-drawn part uses and is built by `build_primitive(kind, s1, s2, s3, axis, edge_map, options)` in [threesweep/sweep.py](../threesweep/sweep.py). All new logic outside the UI is Qt-free (NFR16) and testable headless.

```mermaid
flowchart TD
    loadImg["edges.load_image with alpha"] --> fgMod["foreground.py: resolve foreground"]
    fgMod --> propMod["proposals.py: part masks"]
    samMod["segmentation.py: segment_logits"] --> propMod
    propMod --> fitMod["fitting.py: profile and axis candidates"]
    fitMod --> coreBuild["sweep.build_primitive (unchanged)"]
    coreBuild --> scoreMod["scoring.py: rasterize and rank"]
    scoreMod --> draftMod["draft.py: Draft and ProposedPart"]
    draftMod --> uiMod["Canvas overlays, draft_panel.py, draftview.py"]
    uiMod -->|"edit a mask"| propMod
    uiMod -->|"override or drag a handle"| fitMod
    draftMod -->|"accept"| modelMod["model.py: PartSpec with id, mask, parent"]
    modelMod --> relMod["relations.py: FR18 solver"]
    relMod --> modelMod
```

New modules: `foreground.py`, `proposals.py`, `fitting.py`, `scoring.py`, `draft.py`, `relations.py` (core); `draft_panel.py`, `draftview.py` (UI). Existing files changed: [threesweep/model.py](../threesweep/model.py), [threesweep/edges.py](../threesweep/edges.py), [threesweep/segmentation.py](../threesweep/segmentation.py), [threesweep/synthetic.py](../threesweep/synthetic.py), [threesweep/app.py](../threesweep/app.py).

---

## Phase 1: Foundations (model, data, fixtures)

Goal: everything later phases rely on, with no visible feature yet.

- **Stable part identity** in `PartSpec` ([threesweep/model.py](../threesweep/model.py)):
  ```python
  id: str = field(default_factory=new_part_id)  # short uuid4 hex
  source: str = "manual"   # or "proposed"
  color: int = -1          # palette index, fixed at creation
  mask: str = ""           # base64 PNG of the part region (mask_to_text), "" for manual parts
  parent: str = ""         # id of the part it attaches to
  locked: bool = False
  ```
  Canvas colors come from `spec.color` instead of `i % len(PART_COLORS)`, so colors stay put when parts are removed.
- **Project format v2**: `save` writes `"version": 2`; `load` accepts v1 by relying on dataclass defaults and ignores unknown keys instead of `PartSpec(**p)` failing. Draft proposals are never saved.
- **Safe rebuild**: `Model.update_part(id, new_spec)` builds into a temporary result; on `ValueError` it keeps the previous spec and result and returns the error. `rebuild()` stops silently dropping parts that fail (today `except ValueError: continue`); failed parts are kept and reported.
- **Undo as snapshots**: replace `remove_last` with a stack of spec-list snapshots, so accepting a whole draft is one undo step. `Ctrl+Z` keeps working for manual parts.
- **Alpha input**: `load_image` reads `IMREAD_UNCHANGED`; for 4-channel images it returns BGR composited over a flat color that contrasts the sprite edge, and `Model.alpha` keeps the resized alpha.
- **Attachment fix (WP2 bug, blocks the bottle gate)**: in `attach_depth`, tilt a part to meet two contacts only when its two ends map to clearly different positions along the other part's axis and its midpoint lies outside the other part's silhouette (a handle). A cap or neck whose ends both land at the same end of the body gets a single depth offset, no tilt.
- **Multi-part fixtures** in [threesweep/synthetic.py](../threesweep/synthetic.py): `bottle_with_cap`, `crate`, `mug_parts`, `table` (top plus four legs at known corners), `sprite_rgba`. Each returns `Scene(image, parts)`, where every part has `visible_mask`, `strokes` and `truth`. Masks come from drawing each part alone; visible masks subtract parts drawn in front. [tools/make_samples.py](../tools/make_samples.py) also writes these scenes to `samples/` so they can be opened in the app.

Tests: `tests/test_project_v2.py` (v1 file loads, v2 round trip keeps ids, colors and masks; NFR8 tolerance), attachment test (bottle cap axis within 3 degrees of the body axis, mug handle still attaches as today), alpha load test.

**Checkpoint (stop here).** How to check in the app:
1. `python tools/make_samples.py`, then `python main.py samples/bottle_with_cap.png`.
2. Draw the body (Cylinder, three strokes), then the cap. Open Show 3D (`Ctrl+3`): the cap stands straight on the body instead of leaning.
3. Draw a third part, press `Ctrl+Z`: the last part goes, and the other parts keep their colors.
4. Save the project and open the `.json`: `"version": 2` and an `id` per part. Reopen it with File > Open project: same parts.
5. Open a project saved before this phase (version 1): it still opens with the same parts.
6. Open `samples/sprite_rgba.png` with Show edges on: edges follow the sprite outline and transparent areas show as one flat color.

Suggested commit message:
```
Add part ids, project version 2 and multi-part test scenes

- Parts keep an id, color, mask, parent and lock; version 1 projects still open
- A part that fails to rebuild keeps its previous shape; undo works per action
- Images with an alpha channel keep it
- Short parts on wide ones, such as caps and necks, are no longer tilted
- Synthetic scenes: bottle with cap, crate, mug parts, table, RGBA sprite
```

## Phase 2: Stroke inference for straight parts

Goal: given one part mask, produce ranked, buildable candidates. No UI, no AI.

`fitting.py`:
- **Axis direction**: PCA of mask pixels, trying both principal directions (a squat crate has its axis along the minor direction); scoring decides.
- **Width profile**: sample cross-lines every 5 px along the axis; midpoints give the centerline (robust line fit for straight parts), lengths give the width curve.
- **Round profile**: at each axis end, `cv2.fitEllipse` on edge pixels within one part width of the end. Coverage = share of 72 ellipse samples with an edge within 2 px. The end with higher coverage (a full rim beats a half-visible base) becomes the profile end. Encode major-diameter endpoints as s1, s2 and a minor-axis endpoint as s3. Reject when coverage < 0.5 or the major axis is more than 30 degrees off perpendicular to the axis.
- **Axis end**: silhouette tip minus the minor radius b along the axis, because the far cap center lies b inside the visible tip.
- **Box profile**: convex hull, `approxPolyDP` until 6 vertices, group edges into three parallel pairs. The pair parallel to the axis are side edges; removing them leaves two 3-vertex chains. The chain whose interior corner D = A + C - B has edge support on D-A and D-C is the visible face: s1 = A, s2 = B, s3 = C; the axis runs from (A + C)/2 to the matching point of the other chain.
- **Size modes**: always `free`; add `constant` when width varies by less than 5% and `linear` when a line fits the width curve well.
- Depth flip is not scored: both solutions project to the same outline under the orthographic camera. The existing Suggest depth (AI) handles it.

`scoring.py`:
- Rasterize a `SweepResult`: fill the convex hull of each pair of consecutive projected rings (exact for convex circle and rectangle profiles).
- Metrics: IoU with the visible mask, mean boundary distance divided by part width, edge support (share of slices with ray hits in `result.hits`), complexity rank (straight < curved, constant < linear < free). Pixels in other parts' masks or artist-marked occlusions are excluded from false positives.
- `score = iou - w_b * boundary - w_s * (1 - support) - w_c * complexity`, weights in one `ScoreWeights` dataclass. Status: `ok`; `review` when the runner-up of a different kind or axis type is within a margin; `unresolved` when nothing builds or best IoU < 0.6. Starting values are tuned on the synthetic set and later on real photos (WP7).

In the app: a small "Fit part to selection (AI)" action in the AI toolbar, enabled when an object selection (FR15) has been accepted. It runs the fitter on that mask and adds the best candidate as a normal part. This makes Phase 2 visible before the full draft exists; Phase 4 keeps it for single-part objects.

Tests `tests/test_fitting.py`: on `cylinder`, `cone`, `box`, `bottle_with_cap` and `crate` ground-truth masks, the chosen candidate is the right kind, IoU >= 0.9, and radius, length and edge lengths are within 10% of truth (NFR11). A cuboid mask is not chosen as round and vice versa. Fitting one part stays under 0.5 s.

**Checkpoint (stop here).** How to check in the app (needs the AI models: `python tools/download_models.py`):
1. `python main.py samples/crate.png`.
2. Select object (AI), click the crate, press Enter to accept the green outline.
3. Fit part to selection (AI): a cuboid appears whose outline matches the crate, with no strokes drawn. The status bar names the chosen shape and size mode.
4. Show 3D: the crate is a box with sensible proportions.
5. Repeat with `samples/synthetic_cylinder.png` and `samples/synthetic_cone.png`: each becomes a round part; the cone tapers.
6. Manual drawing still works exactly as before.

Suggested commit message:
```
Infer the three strokes of a straight part from its outline

- fitting.py proposes round and box profiles, a straight axis and size modes
- scoring.py renders each candidate and ranks it against the outline
- New action: Fit part to selection (AI)
```

## Phase 3: Part proposals

Goal: split a foreground into part masks. No UI.

`foreground.py`, resolution order: accepted object selection (FR15 mask) -> alpha -> uniform border color (studio photos and flat sprites) -> ask the user to click the object (reuse the existing Select object flow, then continue).

[threesweep/segmentation.py](../threesweep/segmentation.py): add `segment_logits(image, points, labels)` returning logits plus the decoder's IoU prediction when the export provides it; the image embedding is already cached by `encode`, so one encode serves every prompt.

`proposals.py`:
1. Grid prompts inside the eroded foreground (stride from foreground size, about 30 to 80 points), one decoder call each.
2. Clip each mask to the foreground and clean it with `clean_mask` (keeps real holes such as a mug handle gap). Drop tiny masks.
3. Rank by predicted IoU or a stability score (agreement of the mask at logit thresholds -1 and +1); greedy dedupe at IoU > 0.85.
4. Sample again at distance-transform maxima of uncovered foreground, once.
5. Containment tree (B inside A when most of B lies in A and B is clearly smaller).
6. Split a node into its children only when the children cover most of it, the internal boundary has edge support, and each child fits a sweep (Phase 2 score) better than the parent as one part. Otherwise keep the parent: a printed logo stays texture.
7. Make the final masks disjoint (overlap goes to the smaller, usually frontmost part); small leftovers join a neighbor, large ones become unresolved regions.
8. Record contacts between adjacent parts (shared boundary pixels) for joins in Phase 6.

Without model files: one proposal per connected foreground component, with a message that splitting parts needs the AI models (NFR22).

Tests `tests/test_proposals.py`: a fake segmenter (pattern from [tests/test_selection.py](../tests/test_selection.py)) returns scene masks for clicked points, including fused body-plus-cap masks. Bottle gives two parts, crate gives one, a can with a logo stays one. The real-model test is skipped when files are missing.

Since the draft UI arrives in Phase 4, this phase adds a preview script, `tools/propose_parts.py <image>`. It writes `exports/<name>_parts.png` (already gitignored) with each proposed part in its own color and number, and prints each part's area, status and contacts.

**Checkpoint (stop here).** How to check:
1. `python tools/propose_parts.py samples/bottle_with_cap.png`: the PNG shows the body and the cap as two colored, numbered parts; the printout lists a contact between them.
2. `python tools/propose_parts.py samples/crate.png`: one part.
3. `python tools/propose_parts.py samples/mug_parts.png`: body and handle as separate parts, with the gap inside the handle left open.
4. Rename the `models` folder temporarily and run step 1 again: one part per connected region and a message that splitting needs the AI models.
5. In the app nothing changes yet; Select object and Suggest depth still work.

Suggested commit message:
```
Propose part masks with MobileSAM grid prompts

- foreground.py finds the object from a selection, alpha or a plain background
- proposals.py prompts MobileSAM on a grid, removes duplicates and splits parts
- Without the AI models, each connected region becomes one part
- tools/propose_parts.py writes a colored preview of the proposed parts
```

## Phase 4: Draft in the app (first visible milestone)

Goal: open an image, press one button, see colored numbered parts and their 3D sweeps before any click or stroke.

`draft.py` (Qt-free):
```python
@dataclass
class ProposedPart:
    id: str
    mask: np.ndarray
    color: int
    candidates: list   # Candidate(spec, result, metrics, score), best first
    chosen: int = 0
    status: str = "ok"  # ok, review, unresolved, excluded
    contacts: list = field(default_factory=list)
```
`Draft` orders parts for attachment (largest first, then by contact), builds the assembled preview on a temporary copy of the model, and `accept(model)` turns chosen candidates into `PartSpec`s (`source="proposed"`, mask and color kept) as one undo step.

UI:
- **Toolbar**: "Suggest parts (AI)" in the AI toolbar. `MainWindow` gets an explicit review mode (none, select, depth, draft) so Accept and Reject (Enter and Esc) dispatch by mode instead of the current if-chain.
- **Background work**: one `BackgroundJob` for proposals (overlays appear first), then one per part for fitting, so sweeps appear progressively; the existing `job_id` guard drops stale results.
- **Canvas** ([threesweep/app.py](../threesweep/app.py)): per-part translucent fill, outline and number label at the mask's distance-transform peak. A label map makes hovering a region highlight the same part in the list and 3D view. Accepted-part outlines keep drawing as today.
- **`draft_panel.py`** (dock): numbered list with color swatch, label such as "Part 2 · round section · straight axis", and a status mark (review or unresolved). Buttons: Accept all, Accept part, Exclude, Discard draft.
- **`draftview.py`**: pyqtgraph view with one flat color per part (matching the overlay), next to a fixed side view with a narrow field of view so depth errors show. The existing `View3D` editor stays as is.

Gate (Increment 1 of the document): on `bottle_with_cap`, both regions and both sweeps appear with no part click or stroke; Accept all, save, reopen and the same two parts come back with the same ids and colors. `tests/test_draft.py` (core) and `tests/test_draft_ui.py` (offscreen Qt, fake segmenter). Draft for a two-part image within 5 s on a laptop CPU (NFR13).

**Checkpoint (stop here).** How to check in the app:
1. `python main.py samples/bottle_with_cap.png`, then press Suggest parts (AI).
2. Within a few seconds the body and the cap get colored fills with numbers 1 and 2; their sweep outlines appear one after the other. The window stays responsive.
3. The draft panel lists "Part 1 · round section · straight axis" and "Part 2 · ...". Hovering a region on the image highlights the same row and the same part in the 3D draft.
4. The side view shows the cap sitting on top of the body, not floating or leaning.
5. Press Enter (Accept all): the overlays turn into normal part outlines. Show 3D edits them like hand-drawn parts.
6. `Ctrl+Z` removes both accepted parts in one step; redo by running Suggest parts again.
7. Save, close and reopen the project: the same two parts with the same colors.
8. Run Suggest parts again and press Esc (Discard draft): nothing is added.
9. Try `samples/crate.png` and `samples/synthetic_cylinder.png`: one part each.

Suggested commit message:
```
Show an assembled 3D draft of proposed parts

- Suggest parts (AI) colors and numbers each proposed part on the image
- Sweeps are fitted in the background and appear part by part
- Draft panel with a 3D view and a side view; Accept all or Discard
- Accepting the draft is one undo step and is saved with the project
```

## Phase 5: Review and correction

Goal: the artist fixes any proposal without leaving the draft.

- **Override geometry**: per-part combos Auto, Round, Box; axis Auto, Straight; size mode. Picks the best candidate under the constraint from the cached list; refits only when the list has none.
- **Stroke handles**: the selected part shows s1, s2, s3 and about six axis control points. Dragging rebuilds that part live through the existing preview path (NFR10, 50 ms). The edited candidate is marked artist-edited and is not re-ranked.
- **Mask tools**: split with a stroke (cut along the line, then connected components), merge two parts, add/erase brush, add a missed part with a click (SAM prompt), exclude a region. Each edit refits only the affected parts.
- **Unresolved and review parts**: stay visible in their color. For review parts, show the alternative next to the chosen one. For unresolved ones, the artist draws the three strokes manually; the canvas uses that part's mask for snapping. Accept all is blocked until each unresolved part is drawn or excluded.
- Preview changes stay provisional until accepted.

Tests: override changes kind and survives save and reopen; split of a fused bottle mask yields two parts; a handle drag changes only that part; the crate box fit matches truth within 10%.

**Checkpoint (stop here).** How to check in the app:
1. `python main.py samples/crate.png`, Suggest parts (AI). In the draft panel change the crate from Auto to Round: the outline becomes a cylinder. Set it back to Box.
2. Select the part: s1, s2, s3 and the axis points appear as handles. Drag one corner handle: only this part changes, live.
3. Open `samples/bottle_with_cap.png`, merge the two parts, then use the split tool to draw a line between body and cap: two parts again, each refitted.
4. Erase part of a mask with the brush: only that part refits.
5. Exclude a part: it turns gray and is left out of Accept all.
6. On an image where a part shows as unresolved, Accept all is disabled. Draw that part's three strokes by hand: it snaps to its own region, and Accept all becomes available.
7. Accept, save and reopen: the overridden shape and handle edits are kept.

Suggested commit message:
```
Let the artist correct proposed parts before accepting

- Change a part's shape, axis or size mode from the draft panel
- Drag stroke handles to adjust a proposed part live
- Split, merge, paint, add or exclude part regions; only those parts refit
- Unresolved parts can be drawn by hand before the draft is accepted
```

## Phase 6: Assemblies (curved axes, joins, selective rebuild, locks)

Goal: the mug case: a straight body and a curved handle in the first draft.

- **Curved axes** in `fitting.py`: skeleton by Zhang-Suen thinning written with NumPy and SciPy (no new native dependency, because of the Smart App Control constraint in report Section 3.4). Keep the longest path, smooth it with `smooth_polyline`, and treat it as curved when `total_turning` exceeds 45 degrees, the same threshold as [threesweep/sweep.py](../threesweep/sweep.py). Tips that touch another part's mask become joins; the profile starts at a join (as the README asks of manual handles): s1, s2 across the tip from the distance transform, s3 = midpoint + 0.6 r along the tangent, `flat_curves=True`.
- **Joins**: contacts become `parent` ids on accept, and `attach_depth` attaches to the parent instead of every earlier part.
- **Selective rebuild**: `Model.rebuild(changed_ids)` rebuilds the changed parts and their dependants (parent chain) only.
- **Locks**: a locked part is never rebuilt or moved; its children adapt to it.
- **Join drag**: drag a handle endpoint onto the body in the image, or in depth in the side view; stored as a per-part depth offset. Pinning one join and reshaping the curve while the other join stays on the parent is Phase 6b.

Gate: `mug_parts` proposes a straight round body and a curved round handle; moving one handle join while the body is locked leaves the body's vertices unchanged and the handle reattached.

**Checkpoint (stop here).** How to check in the app:
1. `python main.py samples/mug_parts.png`, Suggest parts (AI).
2. The draft shows Part 1 as "round section · straight axis" and Part 2 as "round section · curved axis", without any strokes.
3. In the side view, both handle ends touch the body; the handle does not lean toward the camera.
4. Lock the body, then drag one handle end to another spot on the body: the handle rebuilds and stays attached; the body does not move.
5. Drag a handle end in depth in the side view: only the handle moves.
6. Repeat with `samples/synthetic_bent_pipe.png`: one curved part.
7. Accept, save and reopen: parent links and locks are kept.

Suggested commit message:
```
Propose curved parts and joins, rebuild only what changed

- Curved axes from the part's skeleton, for handles and pipes
- Touching parts become joins; a part attaches to its parent
- Editing a part rebuilds only it and the parts attached to it
- Locked parts stay fixed while their children adapt
```

## Phase 6b: Pinned join drag

Goal: when one end of a curved part already meets its parent, the artist can pin that end and drag the other. The pinned end stays on the parent. The curve between them reshapes. The parent does not move. This is the same rule for every two-ended attachment, not only a mug handle.

It comes after Phase 6 and before Phase 7. Phase 6 already proposes the curved part, the parent link and the lock. Phase 7 stores surface anchors and solves relations such as parallel legs. Those anchors should sit on joins the artist can already pin.

- **A join** is an endpoint of a part whose region touches another part. The smaller part is the child. The larger one is the parent. A mug handle has two joins on the cup. A spout has one. A bent pipe with no neighbor has none.
- **Pin.** Click a child endpoint that touches the parent. That end is pinned to the parent surface, in the photo and in depth. The parent stays locked.
- **Drag the other end.** With one end pinned, dragging the other end moves only the child. The pinned end stays on the parent. Axis points between the two ends move with a smooth falloff, so the sweep stays a curve and does not kink at the dragged end. The profile stays at the start join, as 3-Sweep expects for a handle.
- **One join or two.** One join: pin it and drag the free end. Two joins: pin one and drag the other. If both ends are pinned, dragging the middle of the axis changes the bend and leaves both joins on the parent.
- **Side view.** The same pin works in depth. Drag a pinned end forward or back. The other pinned end stays on the parent. Only the child moves.
- **Save.** The edited axis, which ends are pinned, the parent link and the lock are kept in the project.

Gate: on `mug_parts`, pin the lower handle end and drag the upper end along the cup. The lower end stays on the cup and the cup's vertices do not change. On `synthetic_bent_pipe`, there is no parent, so there is no join to pin and the pipe stays one curved part.

**Checkpoint (stop here).** How to check in the app:
1. `python main.py samples/mug_parts.png`, Suggest parts (AI).
2. Select the handle. Click the lower yellow end to pin it. The cup does not move.
3. Drag the upper end to another spot on the cup: the lower end stays put, the handle curve follows, and the cup does not move.
4. In the side view, drag one handle end in depth: the other pinned end stays on the cup, and only the handle moves.
5. `python main.py samples/synthetic_bent_pipe.png`, Suggest parts (AI). The pipe has no join to pin.
6. Accept, save and reopen: the pinned ends and the parent link are kept.

Suggested commit message:
```
Let the artist pin one join and drag the other

- A pinned end stays on its parent while the other end is dragged
- The axis between the ends reshapes smoothly and the parent stays fixed
- The same rule covers one-join and two-join parts, not only a mug handle
```

## Rigid surface attachments

Done 2026-12-18. Each sweep end is free, a reviewable proposal, or attached to a point on one target surface. Suggest parts finds the separate contact patches, matches the ends, and refits the terminal segments so the tube meets the seam. A confirmed join is stored as a target id plus a position along that target and around its section. Phase 7 still owns the table-leg solver and the other FR18 relations.

## Phase 7: Relations (FR18) and surface anchors

Goal: the report's table case: legs at the corners, and they stay there.

- **`relations.py`**: `Relation(kind, a, b, params)` with kinds attached (anchor on the parent surface in parent-relative coordinates: position along the axis plus profile-frame u, v fractions), parallel, and feet coplanar.
- **Key idea for the table**: the leg feet lie on a plane parallel to the top's base. Each foot's image position plus that plane fixes its depth, which is what puts the back legs at the back corners.
- **Solver**: `scipy.optimize.least_squares` with bounds over per-part translation and small rotations; locked parts fixed; residuals for attachment, parallelism and coplanarity. It runs after every edit that touches a related part.
- **Draft proposals for relations**: parallel when image axes differ by under 5 degrees, attached from contacts, coplanar feet when at least three parallel parts end at similar heights. The artist confirms them in a relations list in the draft panel.
- Scaling the top moves anchors, so legs follow.

Gate (report Table 6, FR18): on `table`, every leg within 10% of the table width from its true position, and still at the corners after scaling the top. `tests/test_relations.py`.

**Checkpoint (stop here).** How to check in the app:
1. `python main.py samples/table.png`, Suggest parts (AI).
2. The draft shows the top and four legs. The relations list proposes "legs parallel", "legs attached to the top" and "feet in one plane".
3. Before confirming the relations, the side view shows the legs bunched under the middle of the top (the report's Figure 2 problem).
4. Confirm the relations: the side view shows the back legs at the back corners and the front legs at the front corners.
5. Accept, open Show 3D and scale the top wider: the legs move with the corners.
6. Remove the "feet in one plane" relation: the legs return to the old placement, which shows the relation is doing the work.
7. Save and reopen: the relations are kept and the legs are still at the corners.

Suggested commit message:
```
Keep relations between parts (FR18)

- Parallel, attached and same-plane relations, stored with the project
- Relations are solved with bounded least squares; locked parts stay fixed
- The draft proposes relations; the artist confirms them
- Table legs land at the corners and follow the top when it is scaled
```

---

## Cross-cutting rules

- Geometry and proposal code has no Qt imports (NFR16); new primitives or models plug in without changing `build_primitive` (NFR19).
- With AI files missing, everything except AI splitting still works and says how to install them (NFR22).
- AI runs only in background jobs and never changes accepted parts without an explicit accept (G3).
- All tolerances and score weights live in named constants next to the code that uses them, so WP7 can tune them on real photos.
- Each phase ends with `python -m pytest` green in `.venv` (Python 3.13), then the phase is marked done in both plan copies, then the checkpoint message described at the top. The agent does not commit or push and waits for the user before the next phase.
