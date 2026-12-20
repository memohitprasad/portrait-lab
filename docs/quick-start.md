# Portrait Lab 0.1

**Blender 5.3 Â· Windows x64 Â· Experimental**

Open **portrait-lab-demo.blend** and press **F12** for the lit portrait. This fictional adult was generated for testing. The scene includes the mesh, separate eyes, particle hair, two packed textures, lights and a camera. Exit camera view with Numpad 0 and frame Avery with Numpad Period to see the whole body.

## Build a character

1. Start a fresh scene in Object Mode. Leave space at the 3D cursor. The default cube can hide a bust if both occupy the same space.
2. In the 3D Viewport press **N â†’ Portrait Lab**. Choose a straight-on JPG or PNG in **Front**. Add up to four separate photos in the angle slots.
3. To try the supplied example instead, choose **sample-views.png** in **Front** and enable **Three photos in one strip**. This mode reads three equal columns, starting with the front view, and ignores the angle slots.
4. Keep **Separate eyes** on. Start at **2K**. Choose **Full body** for the adult body preset or leave it off for a shoulder bust. Set height, frame and muscle if using a body. Enable **Short hair** for an optional crop.
5. Click **Build Portrait**. Blender may pause for a few seconds. Use **View â†’ Frame Selected**, then **Z â†’ Material Preview**. Use Cycles for a rendered preview of strand hair.
6. Save your project. Each build creates a new collection at the cursor. Move or hide the last one before rebuilding. The eyes follow the head.

## Capture tips

Use photos of the same consenting adult with level eyes, relaxed closed lips and a consistent expression. Take the front photo and a 30â€“60Â° turn each way. Keep the entire jaw and forehead visible. Use soft even light, consistent white balance and a camera at eye level. Avoid filters, glasses, wide-angle selfies and mixed mirrored and unmirrored views.

A single front photo works with less depth information. A strict 90Â° profile may fail detection. Turn slightly toward the camera if an image is skipped. Use one visible face per photo. The add-on does not verify that the photos show the same person.

## Adjust the result

- Lower **Face fit** if the mesh distorts. Remove a problematic angle if you see doubled features.
- Select the mesh and open **Object Data Properties â†’ Shape Keys** for seven sliders. The demo uses Jaw width 0.24, Cheek volume 0.12 and Lip fullness âˆ’0.10 with a body frame of 0.82.
- Adjust **Eye offset** before rebuilding if the eyes clip through the lids. Negative values move them inward. Rotate each eye object for gaze adjustments.
- Play from the first frame for hair dynamics. The simulation is unbaked. Long styles, collisions and custom grooms require manual work.
- **Portrait** is the UV layer for facial projection. **Body** is available for full-body painting. The graphite suit is shader coloring on the body surface.

## Scope and privacy

Facial landmarks guide an adult template. Body dimensions, eye color, hair and unseen areas are estimates or manual choices. Photo lighting remains in the texture. There is no rig, animation capture or calibrated scan.

The add-on processes photos locally using Blender's Python. It packs derived textures into the project. Blender may save input paths in the panel. Clear paths before sharing and treat the mesh and textures as personal data.

## Reinstall

In **Edit â†’ Preferences â†’ Add-ons**, open the menu at top right, choose **Install from Disk** and select **portrait_lab-0.1.0-windows-x64.zip** without extracting it. Enable **Portrait Lab**. The ZIP includes Python source, local runtime, model, credits and licenses.

The project uses [Google MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) and [MakeHuman Community core mesh assets](https://static.makehumancommunity.org/about/license.html). See CREDITS.txt inside the ZIP.
