# Data and viewing

## Input layout

The acquisitions are BigStitcher projects. Each xy position is imaged
through all its depths as one **stack** (BigStitcher calls it a tile; its id
is the `ViewSetup` id, `setup`):

- `dataset.xml`: one `ViewSetup` per stack (size, voxel size, e.g.
  0.157 × 0.157 × 1.0 µm), plus `ViewRegistrations` (calibration and stitching
  affines).
- Stacks are stored either as
    - `bdv.multimg.zarr`: one OME-Zarr v0.5 / zarr v3 group per stack
      (`dataset.ome.zarr/s<setup>-t0.zarr`), with pyramid levels `0…4`
      (levels 1–2 downsample xy only; arrays are (z, y, x), or (t, c, z, y, x)
      read at the first time point and channel), or
    - `bdv.n5`: `dataset.n5/setup<id>/timepoint<t>/s<level>`, stored in xyz
      order and transposed to (z, y, x) on read.

A split dataset (BigStitcher's `dataset.split.xml`, loader
`split.viewerimgloader`) cuts every stack into overlapping blocks, each with
its own registration. It reads as its blocks (`Tile.source` is the stack a
block is cut from). `liconn-err seams DIR --xml dataset.split.xml` checks its
alignment against an analysis of the stacks; analyzing the blocks themselves
as stacks is not supported by the report.

A stack's world position is the composition of its registration affines
(outermost transform listed first). Its z offset, divided by the calibration
z-scale, gives its position on the shared depth axis used for attribution
(`global_z` in `events.json`).

## Viewing results

### Fileglancer data links

A Fileglancer data link serves a shared directory over HTTPS. Its CORS is
open to any origin: the response echoes the requesting page's origin, so
Neuroglancer served from anywhere can read it. The URL is the sharing key
followed by the **absolute** path:

```
https://fileglancer.int.janelia.org/files/<key>/path/to/data/...
```

A data link serves files only; a directory URL answers `NoSuchKey`. The
report's **files** links therefore open the Fileglancer file browser,
`https://fileglancer.int.janelia.org/browse/<share>/<path within share>`.

The key only covers its own directory: a sibling directory returns 404
through it. It also gives read access to everything under that directory, so
no keys or paths are committed. Data links (directory → key) and file shares
(mount point → share name) are set in the
[config file](#local-configuration). Without them the reports still work, but
the viewer has no stacks or overlays and there are no **files** links. Data
links can also be given in the environment as `DIR=KEY` pairs separated by
`;`, which override the file (`liconn_err.links.data_links`):

```bash
export LICONN_ERR_DATA_LINKS="/path/to/my/dir=<key>"
```

### Local configuration

Settings that name personal paths or carry keys stay out of the repository, in
a TOML file (`liconn_err.config`). The first of these that exists is used:

1. the file named by `$LICONN_ERR_CONFIG`;
2. `liconn-err.toml` in the working directory (gitignored in the checkout);
3. `~/.config/liconn-err/config.toml` (or under `$XDG_CONFIG_HOME`).

```toml
root = "/path/to/shared/results"   # analyze without --out writes here

[data_links]                       # directory = Fileglancer sharing key
"/path/to/acquisitions" = "<key>"  # the stacks, for the viewer
"/path/to/shared/results" = "<key>"

[file_shares]                      # mount point = Fileglancer file share name
"/path/to" = "path_to"
```

A data link for the acquisitions puts the stacks in the viewer. One for `root`
lets every report written there open from Fileglancer with its error overlays.
Fileglancer lists the file share names at
`https://fileglancer.int.janelia.org/api/file-share-paths`. The tests ignore
any config file.

### Neuroglancer links

A flagged range's link opens `neuroglancer-demo.appspot.com` with:

- global dimensions `x, y, z` in level-0 voxels (OME-Zarr stacks declare
  scale 1 per level-0 voxel);
- the flagged stack as its own layer (`stack <name>`), drawn on top of a
  `nearby stacks` layer with the affected and neighbouring stacks (up to 8 more,
  one `zarr://` source each). Each source is placed at its BigStitcher world
  offset by a translation-only source transform. A (t, c, z, y, x) stack (the
  fly data) gets a transform of that rank, with t and c as local dimensions
  (`t'`, `c'`; `Dataset.lead_axes`): Neuroglancer ignores a transform whose
  rank differs from the source's and would draw every such stack at the origin.
  Stack layers are opaque, so
  where stacks overlap the flagged stack's own data shows. (Neuroglancer's
  default opacity, 0.5, would mix overlapping stacks and halve brightness.)
- per-stack auto contrast: each layer's `invlerp` range is that stack's median
  1st–99th intensity percentile over tissue slices, taken from the saved
  metrics. Neuroglancer's default uint16 range would otherwise show these
  ~200–4000-count stacks as black;
- the cursor centred on the flagged stack at the flagged range's worst slice, in
  `4panel` layout, so the xz/yz views show the stripe.

`report.html` embeds the same viewer (`neuroglancer-demo.appspot.com` in an
iframe). Clicking a problem's **first flagged slice** / **worst slice** / **last flagged slice**, a stack on the
map, a heatmap cell, a crop in a picture or a flagged range's **show** button loads the 40
stacks nearest to that stack (`report.VIEW_TILES`) and centres on it at that
depth. A heatmap cell inside a flagged range of that panel's kind opens that
flagged range.
Ctrl/⌘-click opens a new tab instead. The stack map outlines the stack in the
viewer, and a track above the charts names the selected problem's depth range
(its lines on every chart) and the viewer's depth (the white line).

**Where to look.** A line under the viewer says, for each jump, what is shown
and what to look for (for less fine detail: tissue between the white lines looks smeared, or just has larger, smoother structures
compared with above and below). It also gives the colour key of the visible
boxes and overlays, and which panel is which: xy top left, xz top right, yz
bottom right, 3D bottom left.

- **The white box** is the flagged range you jumped to: the stack's footprint over its
  flagged slices, or for blur confined to part of the stack, that part (the
  local-blur volume's patches at or above its display floor, connected to the
  blurriest one). In the side views its top and bottom edges are the lines
  where its flagged slices start and end. A **white dot** marks the worst spot (for
  blur, the blurriest) at the worst slice; jumps are centred on it. A change of
  the whole slice (a sideways shift, a brightness or spacing jump) has no worst
  spot: its jumps are centred on the middle of the stack's tissue at the worst
  slice (`view_xy`: the tissue patch nearest the tissue patches' centroid),
  since the stack's middle can be empty in sparse tissue.
- **Zoom:** the flagged slices take about half of the side views, so what is
  above and below them shows too, and blur confined to part of the stack fills
  the xy view. No jump is closer than `report.DETAIL_SCALE` (1.5 level-0 px
  per screen pixel, about 80 µm across a panel), and a change of the whole
  slice no closer than `report.WHOLE_SCALE` (3, about 160 µm), so more of its
  tissue shows (a 1 µm shift is still 2 screen pixels). The page computes the
  zoom from the viewer's size.
- **The 3D panel** shows the visible error overlay as a maximum-intensity
  projection (volume rendering mode *max*): each pixel shows the highest score
  along its line of sight, in the overlay's colour. A thick region is therefore
  not an opaque slab, and a small one keeps its full colour. The boxes are
  drawn there too, and the stacks' cross-sections are hidden while an overlay is
  on. It is tilted so the depth shows. It renders at full
  resolution: `volumeRenderingDepthSamples` (Neuroglancer's *Resolution (3D)*,
  64 by default) is the next power of two at or above the volume's longest
  side in cells (`qc.depth_samples`, 4096 for these stacks), so a ray
  samples every cell.
- **Bright in a chart is bright in the viewer.** Each chart has a served
  volume with the same values and the same colour range (`qc.PANEL_CHANNELS`,
  named in the chart's title, see the table below). A click on the chart turns
  that volume on, drawn with the chart's current colour range, including any
  edit to it. Blur flagged ranges jumped to from the problems or the table show
  `QC: less fine detail, by patch` instead, which shows where in the stack it is blurry.
- **Cross-stack blur is not local blur.** *Blur vs. other stacks at the same
  depth* compares a stack with the other stacks at that depth, while
  `QC: less fine detail, by patch` compares each spot with its own other depths. A stack that
  has less fine detail than its neighbours at every depth, such as the `tile_blur` stacks,
  is bright on that chart and in `QC: less fine detail than other stacks`, but dark in local
  blur. For example, Mouse-B stack 247 at depth 1728 scores 9.2 in both, but
  its highest local-blur score is 1.4, under the floor of 2. Jumps from that
  chart say so.

**What is shown on jumps.** The switches above the viewer choose which of the
relevant layers are visible (this flagged range's box and neighbouring stacks
start on, the rest off):

- error overlay (colours the relevant score layers, which are always on for
  the readout);
- this flagged range's box;
- other flagged ranges (below);
- neighbouring stacks;
- colour stacks (BigDataViewer style).

A further switch, close-up zoom, always uses the close-up zoom.

**Colour stacks.** As in BigDataViewer, each stack gets a colour and overlapping
stacks add up. One layer per stack would make 40 layers, so stacks take one of
four colours by grid position (`links.grid_classes`: a 2 × 2 checkerboard, so
every neighbour differs, diagonals included), one additive layer per colour
(`stacks: magenta`, `stacks: green`, `stacks: orange`, `stacks: azure`), plus the
jump's stack as its own layer in its colour. Horizontal neighbours are
complementary pairs, so a well-aligned overlap of magenta and green turns
white, while a misaligned seam shows coloured fringes. The whole-sample view
at `/neuroglancer?colour=1` uses the same colouring.

**Other flagged ranges** fills, in the flagged-range layer
([What is at a spot](#what-is-at-a-spot)), every other flagged range of the
jump's kind (every kind on a whole-sample view) in the kind's colour (blur
pink, sideways shift green): its stack footprint over its flagged slices. The
range you jumped to keeps its white box instead, so its tissue is not
covered. Without the flagged-range layer (no data link covers the analysis),
the other ranges are boxes, the 500 most unusual (`report.MAX_BOXES`: boxes
travel in every link).

A switch applies at once: it redoes the
last jump with it, so the viewer goes back to that jump's view (the page
cannot read where you have moved to in the viewer, another site's page). To
show or hide a layer without moving, click its name in Neuroglancer's layer
bar. Every page starts from the defaults: the switches are not remembered,
since every report on one Fileglancer shares the browser's storage, so a switch
ticked once would come back on every report. The error overlay and other
flagged ranges start off because their colour hides the tissue to judge.

The jump's stack is its own layer (`stack <name>`, layer 2), drawn on top of
`nearby stacks` (layer 1: the other 39 nearest stacks, one data source each,
contrast set to the median of theirs). Where a flagged range sits at a stack's edge,
the overlap therefore shows that stack's data. Switch neighbouring stacks off,
or press 1 in Neuroglancer, to see it alone. Press 2 to see what the
neighbours imaged there. The flagged-range layer and the relevant error layers
follow, then the other score volumes (on but transparent, for the readout).

Hover over (or tab to) *how it's computed* in a heatmap title, or a kind in
the problems, the stack outliers or the table, to see how that score is
computed and when it is flagged, with the run's own thresholds
(`report.how_texts`).

Fileglancer and the `serve` server are on Janelia's internal network. Chrome
asks once before a public page (Neuroglancer) may reach internal hosts; allow
it, or stacks fail with *No zarr metadata found*. The report passes that
permission on to its embedded viewer.

Links are only generated for OME-Zarr stacks under a known data link. N5 stacks
get a Fileglancer link only.

### What is at a spot

Point at any spot in the viewer, and Neuroglancer's layer bar reads out each
layer's value under the mouse. The page cannot read where you are in the
viewer (another site's page), so this readout lives in the viewer itself:

- **`QC: flagged range`** names the flagged range there: its number (the
  table's #, worst-looking first, `report.step_order`), kind, how bad, stack
  and slices, for example `57 less fine detail, major · stack 331 slices 6042–6161`.
  Nothing (or 0) means nothing is flagged there. Where ranges of several kinds meet, or
  stacks overlap, it names the lowest number. It draws nothing unless the
  **other flagged ranges** switch is on. Its segment list (its tab in the
  layer panel) has every range's label and, as its description, what it
  looks like and its problem.
- **The `QC:` score layers** read out their scores there. `QC: fine detail
  lost (%)` is the plainest for blur: the share of the stack's usual fine
  detail that is missing, against its unflagged slices (score column
  `fine_detail_rel`, [How unusual versus what you
  see](detection.md#flagged-ranges-and-their-kinds)). 50 or more is obvious blur, so a
  blurry slice the rules miss still reads as blurry.
  The volumes round their values to a step of 1/2, 1/4, … (`qc.READOUT_STEP`;
  whole percents for fine detail lost and spacing), which float32 stores
  exactly, so they read as 0.5 or 3.25, not 0.44999998807907104.

Neuroglancer reads out only layers that are on. So the score layers stay on,
transparent and not volume-rendered, and the error overlay switch only
colours the relevant ones (the other flagged ranges switch, the flagged-range
layer). Clicking a layer's name in the layer bar turns it,
and its readout, off. The flagged-range layer is written by `report`
([Error volumes on disk](#error-volumes-on-disk)); `serve` has the score
layers only.

## Error volumes on disk

`liconn-err report DIR` writes every error volume below to
`DIR/volumes/<volume>.ome.zarr` (`qc.write_volumes`), and the flagged-range
volume (`qc.write_flagged`, below). The layout is what
`serve` publishes: a single-scale OME-Zarr v0.5 group whose array `s0` is the
whole grid, float32 and gzip-compressed. Chunks are 64 slices by the full xy
grid, and chunks without any score are not stored. When a Fileglancer data link
covers `DIR` (for example one in the [config file](#local-configuration)),
`report.html` lists them as overlay layers at their Fileglancer URLs. The
report then shows them when opened from Fileglancer or from disk, with no
server running, and can be sent as a link.

**The flagged-range volume** `volumes/flagged.ome.zarr` has the same grid and
layout, as uint32: each cell holds the number of the flagged range there (as
numbered in that run's report; 0 where nothing is flagged). Its labels and
descriptions are Neuroglancer segment properties in
`volumes/flagged_properties/info`, the layer's second source, so the viewer
shows a number's label on hover.

The volumes are a snapshot: they change only when `report` runs again, and a
re-run may renumber the flagged ranges.
Fileglancer sends `Last-Modified` but no `Cache-Control` header, so after a
re-run a browser may show old chunks until a hard refresh.

## Live error overlays

`liconn-err serve DIR` shows the detection scores as volumes you can scroll
through, and view in 3D, on top of the raw stacks, without writing them: a
[chunkmirage](https://github.com/JaneliaSciComp/chunkmirage) server computes
each chunk when Neuroglancer asks for it, from the saved per-slice metrics and
per-patch grids.

```bash
uv sync --extra serve           # installs chunkmirage
uv run liconn-err serve results/mouse_a
# report:       https://<workstation-ip>:8000/report   (the first free port from 8000; --port sets it)
# neuroglancer: https://<workstation-ip>:8000/neuroglancer   (?colour=1 colours stacks BigDataViewer-style)
```

Open the printed `/report` URL. The server builds the report once, at start-up,
from the same per-patch scores it serves (it prints `report ready`, then
`scores ready` when every stack is scored); a request made before that waits
for it. The embedded viewer and every flagged range's **show** or
**neuroglancer** link then include these layers:

| layer | what it shows | shown from → saturated |
|---|---|---|
| `QC: less fine detail, by patch` (visible; volume-rendered in 3D) | each 80 µm patch scored against that patch position's own baseline along z (same combination as the per-slice blur score), so a region that is always softer, for example one full of nuclei, does not light up. Metrics and scores are pooled over each patch's 3 × 3 neighbourhood (median) | 2 → 8 (robust z) |
| `QC: less fine detail, by slice` | the per-slice blur score, over the stack's footprint: the *Blur vs. the stack's other depths* chart | 1.5 → 8 |
| `QC: fine detail lost (%)` | 100 × (1 − `fine_detail_rel`): the share of the stack's usual fine detail missing at that slice, over its footprint: the *Fine detail lost* chart ([What is at a spot](#what-is-at-a-spot)) | 30 → 90% |
| `QC: less fine detail than other stacks` | each stack's blur score against the other stacks at the same global depth (median and spread across stacks), over its footprint: the *Blur vs. other stacks* chart. Computed once from every stack's metrics (about 1.4 s for Mouse-B's 36 stacks) | 1.5 → 6 |
| `QC: sideways shift (um)` | shift residual between adjacent slices | 0.16 → 1.26 µm |
| `QC: change between slices (×)` | mid-band decorrelation vs. its baseline | 1.2 → 3× |
| `QC: spacing off (%)` | `dz_um` vs. its long baseline | 10 → 50% |
| `QC: brightness change (%)` | mean intensity vs. its short baseline | 5 → 30% |
| `<kind> flagged ranges` | a box per flagged range (stack footprint × flagged slices), in the kind's colour (blur pink, sideways shift green); hover for kind, scope and usual causes. In a written `report.html` only without the flagged-range layer | |
| `this flagged range` | the flagged range you jumped to (white): its box and blurriest spot | |
| `QC: flagged range` | written reports only (not `serve`): the flagged range under the mouse, by number and label ([What is at a spot](#what-is-at-a-spot)) | |

Jumping to a heatmap cell switches on only the volume with that chart's
values (`qc.PANEL_CHANNELS`), at the chart's colour range. Jumping to a
flagged range switches on the volume of its kind (`qc.FOCUS_CHANNELS`):

- blur turns on `QC: less fine detail, by patch`;
- a sideways shift turns on `QC: sideways shift`;
- a sudden change between slices turns on `QC: change between slices`;
- a spacing jump turns on `QC: spacing off`;
- a brightness jump turns on `QC: brightness change`.

Bad slices (blank, repeated, saturated) show only their boxes. The
other score layers stay on, transparent, for the readout. The report's charts take
their colour ranges from the same table as the volumes (`qc.DISPLAY`), so the
two cannot drift apart.

Each flagged range's own link (in `events.json` and `summary.md`) carries
its own box only. The server's whole-sample view carries a box for every
flagged range. The static `report.html` fills the other flagged ranges in its
flagged-range layer; without that layer (no data link covers the analysis)
its jumps carry boxes for the 500 most unusual (`report.MAX_BOXES`).

**How the volumes are built.** They are stitched on one world grid in the
same level-0 voxel units as the placed stacks. A cell is one patch in xy (512
level-0 px = 80 µm at level 2) by one analyzed slice in z. Where stacks
overlap, the worse value wins, and cells outside tissue are 0 (transparent).
In the local blur volume, a patch is tissue at the stack's tissue floor,
which is at least 0.75× the dataset's median floor
([Tissue patches](metrics.md#tissue-patches)).
Single patches are noisy along z, but that noise does not line up between
neighbouring patches, while a stripe or a defocused stack does. So the local
blur volume takes the 3 × 3 median of each patch's metrics before scoring and
of the scores after: one odd patch stays dark, and the resolution is about one
patch at a blurry region's edge. The display floors keep clean slices of the
reference datasets nearly clear ([Validation](validation.md#error-volumes)).
Each volume is a single-scale OME-Zarr v3 image with its origin in the
metadata, so no layer transform is needed.

**Viewing tips.** Toggle layers in the layer panel, and change an overlay's
colour, opacity and range in its shader controls. For a 3D view, set
`QC: less fine detail, by patch` to volume rendering (layer tab → *Volume rendering*, mode
*max*) in the 3D panel.

**Limitations.** The served overlays only work while the server runs (the
volumes `report` writes to disk need no server). The server
speaks https with a self-signed certificate, which each browser must accept
once. Scores use the analysis defaults (`DetectConfig()`).
