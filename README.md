# Portrait Lab

Create an editable portrait in Blender from a front photo and up to four other views. Portrait Lab fits a head template, projects the photos onto a skin texture, and builds a bust or full character in a new collection.

**Experimental v0.1.0 · Blender 5.3 · Windows x64**

[Download the Blender extension](https://github.com/memohitprasad/portrait-lab/releases/download/v0.1.0/portrait_lab-0.1.0-windows-x64.zip) · [Open the demo](https://github.com/memohitprasad/portrait-lab/releases/download/v0.1.0/portrait-lab-demo.blend) · [Quick start](docs/quick-start.md) · [All releases](https://github.com/memohitprasad/portrait-lab/releases)

| AI-generated reference views | Blender render |
| :--- | :--- |
| ![Three views of the same fictional adult](docs/sample-views.png) | <img src="docs/render.png" width="265" alt="Cycles render of the fitted character with optional hair"> |

The example uses a synthetic subject, a procedural haircut and three small shape-key adjustments. Facial likeness is approximate. The biggest limitation in this version is that different people can still look like the same underlying template.

## Install and try it

1. Download **portrait_lab-0.1.0-windows-x64.zip** from the [release assets](https://github.com/memohitprasad/portrait-lab/releases/tag/v0.1.0). Leave it zipped. GitHub's automatic source archives omit the runtime.
2. In Blender, open **Edit → Preferences → Add-ons → menu → Install from Disk**. Select the ZIP and enable **Portrait Lab**.
3. In an empty scene, switch to Object Mode, press **N** in the 3D Viewport and open **Portrait Lab**.
4. Try the [sample strip](https://github.com/memohitprasad/portrait-lab/releases/download/v0.1.0/sample-views.png). Select it under **Front** and turn on **Three photos in one strip**. For separate photos, leave that option off and select one file per slot.
5. Click **Build Portrait** and wait for processing. Choose **View → Frame Selected** and **Z → Material Preview**. Press **F12** in the demo scene for a lit render.

## What you can edit

- Seven shape keys for the jaw, cheeks, chin, nose and lips
- A packed facial color texture at 1K, 2K or 3K and a procedural pore shader
- Separate eyes with iris color, pupil size and placement controls
- Optional adult body presets with height, frame and muscle settings
- Optional short particle hair with dynamics

## How it works

A local Python worker detects landmarks with MediaPipe, aligns the views and uses 79 surface controls to deform a MakeHuman-based template. The worker blends the photos into a face texture. Blender creates the mesh, materials, eyes and hair. The project runs without Unreal Engine, a cloud service or a paid add-on.

Use soft lighting, a neutral expression and 30–60° turns. Strict profiles can fail detection. Photo lighting may remain visible in the skin. Body shape, hair and unseen features are estimates. This build has no animation rig. Validation used the supplied synthetic example.

**Privacy** · Use photos you have permission to process. Processing is local. Saved scenes can contain source paths and recognizable textures. Clear paths before sharing and avoid posting personal photos in public issues.

## Build from source

Run the following from the repository root with Python 3.11+ installed. Only the build step downloads dependencies.

```sh
python tools/build.py
blender --background --factory-startup --command extension validate dist/portrait_lab-0.1.0-windows-x64.zip
```

The script checks the SHA-256 digests of the Windows MediaPipe wheel and the Face Landmarker model. To build offline, place the two files named in [tools/build.py](tools/build.py) in `.cache/` or point `PORTRAIT_LAB_CACHE` at an existing cache. Install and enable the built ZIP in a test profile before running the integration test.

```sh
blender --background --python-exit-code 1 --python tests/smoke.py
```

## Feedback and credits

[Report an issue](https://github.com/memohitprasad/portrait-lab/issues/new) with your Blender version, operating system, view angles and steps to reproduce. The next development focus is facial likeness.

Original code is licensed under [GPL-3.0-or-later](LICENSE). Mesh data is derived from MakeHuman Community core assets. MediaPipe and other bundled components retain their respective terms. See [credits and sources](portrait_lab/CREDITS.txt) and the notices included with the extension.
