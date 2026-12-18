# AssetForge: assisted 3-Sweep for game props

Design proposal for T2609 — 18 December 2026

When an artist opens a sprite, drawing or photograph, AssetForge should suggest the object's parts and overlay each one in a different color. For each proposed part, the app should choose a geometry type, infer all three strokes and build a 3D preview automatically. The artist can accept the whole draft or correct individual parts. Every accepted part retains its 3-Sweep controls through export to Unity.

```mermaid
flowchart TD
    A["Open image"] --> B["Propose part masks within the foreground"]
    B --> C["Show colored overlays and numbered parts"]
    C --> D["For each mask, fit candidate profiles and axes"]
    D --> E["Build candidate sweeps and select the best fit"]
    E --> F["Show assembled 3D draft; flag uncertain parts"]
    F -->|Split, merge or paint a mask| C
    F -->|Override shape or draw strokes| G["Rebuild affected part with the same 3-Sweep core"]
    G --> F
    F -->|Accept| H["Save editable parts, texture and export LODs and colliders"]
    H --> I["Assemble Unity prefab"]
```

*Figure 1. Proposed workflow. The artist can inspect the overlays while the draft builds. Automatic part proposals, geometry selection and prefab assembly are new work. The sweep builder, manual strokes, optional depth hints and mesh export already exist.*

## First release scope

Start with static, manufactured props whose parts have round or rectangular cross-sections, such as mugs, bottles and crates. Author on a desktop and profile the exported asset on a target phone. A part the fitter cannot explain stays available for manual construction or an artist-approved approximation.

## What exists and what changes

Baseline: repository main at `e7c8d25` and the T2609 Analysis and Requirement Report v2, §§3.1–3.3, Tables 5, 6 and 8. “Implemented” describes source present in this revision. Report targets and the proposals below still require validation.

| Stage | Implemented in the repository and report | Report plan or new proposal |
| --- | --- | --- |
| Reference | FR1–2, FR23. Load a color image, resize the working copy, detect Canny edges and show the rights notice. `edges.py`, `app.py`. | New: preserve source resolution and alpha. Map preview coordinates to the original for texturing. |
| Selection | FR15. MobileSAM accepts positive and negative clicks. An accepted foreground mask guides snapping. `segmentation.py`, `model.py`. | New: automatically propose multiple masks, overlay them in distinct colors and let the artist split, merge, add or remove parts. |
| Construct | FR3–6. Draw two profile gestures and an axis. Build round or rectangular sweeps with live edge snapping. `primitives.py`, `sweep.py`. | New: choose the profile and axis for each proposed part, infer its gestures and build the assembled draft automatically. FR17 plans closed free-form profiles as a later extension. |
| Place and edit | FR7–9, FR14, FR16. Heuristic depth attachment, upright correction, transforms, hollowing, undo last part and optional depth flip. `model.py`, `view3d.py`. | FR18 plans persistent relations. New: editable surface anchors, stroke handles, locks and undo for accepted proposals. |
| Appearance and project | FR10, FR13, FR21–22. Photo texture, background fill, repeat or mirror the back, JSON save/rebuild. `mesh.py`, `texture.py`, `model.py`. | New: show hidden surfaces at review, allow a plain back color and save accepted controls with part IDs. |
| Engine output | FR11–12. Derive LODs and colliders, export GLB/OBJ and collider JSON; normalize size to a unit box. `gameready.py`, `export.py`. | FR19 plans mesh union; FR20 plans a host plugin (Blender first). NFR15 calls for engine import checks. New: Unity prefab assembly, physical size, pivots and device budgets. |

Implementation references use filenames under `threesweep/`. The report marks FR1–16 and FR21–23 as prototype features. Table 6 supplies acceptance criteria for FR17–20. FR20’s in-host modeling workflow is broader than the proposed Unity importer.

## How to infer the three sweeps

Add a proposal step before `Model.add_part`. Its output uses the same working-image coordinates and `PartSpec` fields as a hand-drawn part. Keep image-to-camera conversion inside the existing geometry code.

### 1. Suggest parts and overlay them on the image

Use sprite alpha to bound the foreground when available. For an opaque image, seed MobileSAM with a coarse grid of foreground candidate points, reuse one image embedding across prompts and request an object click if the scene contains multiple plausible subjects. Sample again in uncovered regions to find small parts. Filter near-duplicate masks by overlap. Where a mask contains smaller candidates, prefer a split when image edges support the internal boundary and the smaller regions each admit a plausible sweep. Preserve openings such as the gap in a mug handle. A printed logo can stay in the texture when it adds no distinct shape.

Overlay each suggested part with a translucent fill, an outline and a numbered label linked to the parts list. Keep IDs and colors stable when other parts change. Hovering or selecting a region highlights the same part in the 3D preview. The artist can split a fused mask with a stroke, merge fragments, paint an edge, add a missed part or dismiss a decorative region. A mask edit triggers a fresh fit for the affected parts. If model weights are unavailable, offer the existing manual three-stroke workflow.

### 2. Choose a geometry and infer its strokes for every part

For a round part, fit an ellipse to visible rim edge points using OpenCV `fitEllipse` and reject fits with weak arc coverage. Encode the major diameter endpoints as s1 and s2 and one minor-axis endpoint as s3. For a box, simplify the rim contour, fit two adjacent edge directions and encode their three ordered corner points. Try both circle and rectangle candidates if both are plausible.

Estimate a straight centerline from the part mask’s principal direction and midpoints between opposite boundaries. For a curved pipe or handle, trace a pruned medial axis and propose endpoints from its tips or contacts with neighboring masks. Smooth the polyline and anchor its start at the projected section center. Try the existing constant, linear and free size modes where the observed width supports them. A curved handle can thus use a round section with a bent axis, and a tapered bottle can use a round section with varying width.

### 3. Rebuild and score the outline

Run each valid candidate through `build_primitive(kind, s1, s2, s3, axis, edge_map, options)`. Rasterize the projected rings and caps. Rank by visible-mask intersection over union and boundary distance normalized by part width. Penalize poorly supported edges and unstable candidates. Exclude artist-marked occlusions from scoring. Tune the acceptance margin on held-out props.

Automatically select the best supported profile, axis and size mode for each part. Use the simpler candidate when fits are comparable. Place the resulting sweeps together using the current attachment heuristic and show the 3D draft beside the colored source image. Label each part with its chosen geometry, such as “Part 2 · round section · curved axis.” The artist can accept the draft in one action, change a type, or drag a stroke handle and see the revised sweep.

If competing profiles score similarly or the rim is hidden, flag the choice for review and show the alternative or request the missing gesture. If no candidate is geometrically valid, keep the colored region visible as an unresolved part. Let the artist draw its strokes or exclude it before accepting the complete asset. Preview changes stay provisional until accepted. Include a side view so an artist can catch depth errors that the source silhouette cannot reveal.

[OpenCV contour and ellipse functions](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html) · [Original 3-Sweep method, Chen et al.](https://doi.org/10.1145/2508363.2508378)

## Artist control, project data and Unity delivery

### A mug from sprite to prefab

**Body.** On import, the app overlays the body in blue (Part 1) and the handle in orange (Part 2). For the body it chooses a round section and a straight axis. An ellipse fits the lip and opposing edge hits set the width down the cup. The artist can adjust the lip opening and wall thickness.

**Handle.** The app proposes a round section, a curved axis and two joins where the handle meets the body. Both sweeps appear in the first draft. If a join floats in the side view, the artist drags that endpoint onto the cup and locks the body while the handle rebuilds.

**Depth.** Depth Anything V2 Small already compares the direction of a tilt with a relative-depth trend. Keep its accept/reject control. A side-view depth drag and a surface anchor resolve ambiguous offsets. For FR18, store anchor positions relative to the parent part and solve attachment, parallel or coplanar residuals with bounded SciPy least squares. Locked transforms remain fixed.

**Appearance.** Use the current photo UV projection and background fill. Preview repeat or mirror on the back. For a mug with a logo on one side, offer a plain back material. The user supplies the intended physical size and pivot before export.

### Persist edits once, derive meshes from them

Give every part a stable ID. Save accepted profile points, axis, mask reference, sweep options, 3D edits and parent anchors. Keep draft proposals separate. Build into a temporary result; on failure, retain the previous accepted part. Rebuild only edited parts and their dependants. Load version 1 JSON by supplying default IDs and empty anchors. Reopening a project should work with the AI models offline.

### The Unity handoff

Generate three LOD meshes in one common coordinate frame. Export a GLB per level and a manifest with IDs, scale in metres, pivots, material references and collider dimensions. The proposed Unity Editor importer uses glTFast, groups renderers into an `LODGroup`, instantiates simple box or convex colliders and saves a prefab. Keep collider meshes out of the visible renderers. Confirm the mug opening remains usable if gameplay requires objects to fit inside.

[SciPy bounded least squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) · [Unity glTFast documentation](https://docs.unity3d.com/Packages/com.unity.cloud.gltfast@6.10/manual/index.html)

## Implementation order and evidence for release

### Build in three increments

| Increment | Deliverable | Decision to advance |
| --- | --- | --- |
| 1. Suggest and fit parts | Generate candidate masks, display distinct numbered colors, choose round or rectangular sections and build straight sweeps. Add split, merge and geometry override. | On a bottle with a cap, show both proposed regions and their fitted sweeps before any part click or stroke. Override one shape, then save and reopen the accepted draft. Compare the box fit on a crate. |
| 2. Support assemblies | Add curved axis proposals, stable IDs, selective rebuild and surface anchors. Implement report requirement FR18. | On a mug, propose a straight body and curved handle. Correct one join while the locked body stays fixed. On the report’s four-leg table, keep legs within 10% of table width from their true locations and at the corners after scaling. |
| 3. Deliver a mobile prefab | Create the scale/pivot manifest, Unity importer, `LODGroup` and colliders. Allow design-specific texture sizing. | Import into a clean Unity project. Check physical dimensions, LOD alignment, collider placement, material fidelity and frame time on the chosen phone. |

### Measure artist time and reconstruction quality

Pair manual and assisted runs on the same unseen inputs, alternating order across artists. Include clean sprites, stylized artwork and cluttered photos; retain synthetic fixtures with known dimensions. Against artist-labeled reference parts, count missed, fused and spurious regions. For correctly identified parts, record how often the artist keeps the proposed profile and axis. Measure time to the first 3D draft, active minutes to an accepted prefab and the number of corrections. Judge the side and back views and time a follow-up edit. Report individual failures as well as medians.

Proposed pilot gate: at least 25% lower median hands-on time than manual 3-Sweep with equivalent artist-rated quality. Retain the report’s 10% known-dimension tolerance (NFR11). Set texture memory, triangle, material and frame-time limits per target scene and device before the pilot. These are evaluation criteria; the assisted pipeline has no measured results yet.

### Model and distribution choices

Use the two local ONNX models already integrated. MobileSAM supplies masks and Depth Anything V2 Small supplies relative tilt hints. Classical geometry proposes and builds the parts, so the first release needs no additional generator or paid inference API. Track checkpoint versions, conversion notices and licenses. The Small depth weights use Apache 2.0; the larger V2 weights use noncommercial terms. Review PyQt6 licensing before proprietary distribution.

[MobileSAM](https://github.com/ChaoningZhang/MobileSAM) · [ONNX export](https://huggingface.co/Acly/MobileSAM) · [Depth Anything V2 licenses](https://github.com/DepthAnything/Depth-Anything-V2#license) · [PyQt6 terms](https://www.riverbankcomputing.com/software/pyqt/intro)
