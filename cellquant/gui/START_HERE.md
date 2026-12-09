# Start here: CellQuant without coding

CellQuant finds nuclei (or cells) in fluorescence microscope images and counts how many are positive for each marker, for one image or a whole experiment. You check every result by eye in the napari window.

**CellQuant does not decide whether a result is biologically right.** Check the outlines and the positive calls against your experiment, and keep your original images untouched.

This guide shows the Windows steps; [Mac and Linux](#mac-and-linux) differ only in how you install and open CellQuant. If you have never used CellQuant, do the practice run first (about 15 minutes). It has a known answer, so you can tell your settings work.

## Install and open

1. Keep the CellQuant folder somewhere simple such as `C:\CellQuant-main`, not inside OneDrive or `C:\Program Files` (the installer warns if it is). In the CellQuant folder, double-click **`Install CellQuant.bat`**. If the computer has no conda, it offers to download and install **Miniforge** (free, about 150 MB, for your user only); press Enter to accept. It then checks the computer and recommends a Cellpose engine:
   - **Cellpose-SAM (Cellpose 4)**: most accurate. Best with an NVIDIA GPU.
   - **Classic Cellpose (Cellpose 3)**: lighter. Faster on computers without a GPU.

   Press Enter to accept each suggested answer. Installing both engines (the default) lets you choose later. Leave the window open until it says **Install finished**. It can take 10 to 30 minutes.
2. Double-click **`Open CellQuant.bat`**. It asks what to open: CellQuant with an installed engine (press Enter for the recommended one), or **QuantAnalysis only** for statistics and graphs of saved results, without the image viewer. The napari window can take a minute to appear. Keep the black window open while you work.

**Success check:** a napari window opens with a **CellQuant** panel on the right. The panel's first tab is **Start**.

If the install fails, it opens `install_last.log` in Notepad (it is in the CellQuant folder, or in `%LOCALAPPDATA%\CellQuant` when that folder cannot be written to). See [When something looks wrong](#when-something-looks-wrong).

### Mac and Linux

The installer asks the same questions as on Windows and also installs Miniforge if needed.

- **Mac:** double-click **`Install CellQuant.command`**, then **`Open CellQuant.command`**. If macOS says the file cannot be opened because it is from an unidentified developer, open **System Settings → Privacy & Security** and click **Open Anyway**, or open **Terminal**, type `bash ` (with a space), drag the file into the Terminal window and press Return. Cellpose runs on the CPU on a Mac, so the installer recommends Classic Cellpose.
- **Linux:** open a terminal in the CellQuant folder and run `bash "Install CellQuant.sh"`, then `bash "Open CellQuant.sh"`. Computers with an NVIDIA GPU get GPU support automatically.

The log is `install_last.log` in the CellQuant folder.

## What to click (the short version)

The CellQuant panel has a **Start** tab and six numbered tabs, each showing its number and name (hover a tab for its full name). Work from left to right. Every tab has a one-line "what to do" at the top (hover it for details and how to tell it worked) and a **Next →** button. If Next is greyed out, the line beside it says why. A tab you cannot open yet is greyed out too, and the line under the tabs says why, for example *Steps 3-6 unlock after step 2: Run this image first.*

1. **Start → Try practice images** (first time) or **New experiment…**
2. **1 Images**: add images and check the channel names.
3. **2 Find** (*Find objects*): pick the nuclear channel, **Preview**, then **Run this image**.
4. **3 Fix** (*Fix outlines*, optional): delete debris or fix outlines.
5. **4 Markers**: tick the marker channels, **Set up markers** (afterwards, ticking or unticking a channel applies by itself).
6. **5 Check**: drag the **Cutoff** slider until the green (positive) objects look right (choose under **Applies to** whether it is for this image or all images), then **Approve**.
7. **6 Results**: **Run all images**, then **Export results…** (it makes a new dated folder inside the folder you choose).

A ✓ appears next to the name on each tab as you finish it. The **Start** tab shows your progress and a **Continue** button that takes you to the next unfinished step. It also has a **More tools** group: **Plan…**, **Measure…**, **Output glossary…** and **Keyboard shortcuts…** (also under **Help**). **Open a results folder in QuantAnalysis…** there opens saved results for statistics and graphs without going through the steps.

The bar at the bottom of the window is shared by all steps. It shows which image is on screen (**◀ Previous image**, **Next image ▶**), the units, progress, and messages; **Pause**, **Resume** and **Cancel** sit beside the progress bar. Run buttons are in the steps. If the window is narrow, scroll the bar sideways. Hover over any control to see what it does.

---

## Practice run (do this first)

1. On the **Start** tab, click **Try practice images** and choose a folder, for example Documents. CellQuant makes a folder called *CellQuant practice* with three images (a nuclear stain and two markers) and opens it.
2. Follow the steps below. The practice images have 40 nuclei each. Their expected answers are in *CellQuant practice/README.txt*:

   | Image | Marker A+ | Marker B+ | Both |
   |---|---|---|---|
   | practice_1.tif | 10 (25%) | 20 (50%) | 5 |
   | practice_2.tif | 20 (50%) | 10 (25%) | 5 |
   | practice_3.tif | 30 (75%) | 20 (50%) | 15 |

**Success check:** after step 6, your numbers match the table.

---

## Step 1: Images

1. On the **Start** tab, click **New experiment…**. Give the experiment a name, choose two folders, and tick the file types:
   - **Image folder**: the folder that holds your images. CellQuant only reads it; your images are never changed. As soon as you type or pick it, the dialog counts the images, for example *Found 12 images (9 ND2, 3 TIFF) in E14.5_E17.5 and its subfolders*; check it is the folder you meant (hover the note for the count in each subfolder). A folder that does not exist is flagged in red and **OK** stays off.
   - **Look for**: tick **ND2 files**, **TIFF files**, or both. Only the ticked types are taken from the folder; the count follows the ticks and says how many of the other type are left out.
   - **Results folder**: where CellQuant saves its settings, results and exports (`experiment.json`, `recipes/`, `runs/`, `exports/`). Until you type your own, it is suggested as a new folder beside your images, for example *E14.5_E17.5 CellQuant results*. Click **Browse…** to choose somewhere else. In the folder picker, **New folder** makes one. If you choose the image folder itself (or a folder inside it), CellQuant asks you to confirm. If the folder already has results from an earlier CellQuant run, CellQuant asks whether to **Overwrite** them or **Create new folder** beside it.
   Use **Open experiment…** on the Start tab later to reload that results folder. There is no separate **Save** — include flags, sample names, metadata and pixel sizes are written automatically. Delete the results folder yourself if you no longer want it.
2. CellQuant finds every file of the chosen types in the image folder and in all its subfolders. **Add folder…** and **Add images…** (at the top of this tab) add more to the same experiment later, taking the file types chosen in **New experiment…**. With no experiment open, this tab says to go to the Start tab.
3. **Check the list before going on.** Each image is shown by its path inside the folder you chose, for example *mCherry cont/Retina 2/image.nd2*, so files with the same name in different folders are told apart. Hover over a path to see the full location. The list also shows each image's number of **Slices**, its **Channels**, **µm/pixel** and **Objective**. Subfolder names are copied into **Folder 1**, **Folder 2**, … columns, which identify the experimental condition and can group results.
4. Read the yellow notes above the list. They say which folder was searched, how many images were found, which folders had none, and anything to watch for, such as images taken at different magnifications or Z-stacks.
5. Open an image and check the blue **channel order** box, for example *Channel 1 = Green · Channel 2 = Red · Channel 3 = Far Red*. Names come from the file. Napari layers use the same labels. To call a channel by what it stains (for example *OTX2* instead of *AF594*), click **Rename…** beside the channel order box and type the names (renaming a channel's layer in napari's layer list does the same): CellQuant keeps that name for every image, and the channel lists, markers and exported columns use it. Rename before **Set up markers** in step 4 when you can. Do not rename channels to label experimental conditions — use Sample name and Folder columns for that.
6. If **µm/pixel** says *not set*, enter the pixel size (from the microscope software's image properties) and click **Set sizes (µm)**. The menu below it chooses which images change: this image and every image without a size (the default), this image only, or every included image. Without a pixel size, sizes are in pixels. For Z-stacks, **Z step** is the distance between slices; ND2 files include it (the **Slices** column shows, for example, *7 × 1.5 µm*). 3D volumes need it.
7. Choose which images to analyze. Everything listed is included at first. Untick **Include** to leave an image out. **Show ND2 only** / **Show TIFF only** and the filter box (for example *Retina 2* or *Control*) narrow the list.

   The line above the list says how many images are included. Left-out images are never deleted, are skipped by **Next image ▶**, and are not analyzed by **Run all images**. Tick them again at any time.
8. Optional: edit **Sample name**, or click **Add column…** (below the list) and name a column such as *Genotype* or *Age*, then type or paste values into it. Names already used by the list or the exported files are refused. Pasting columns from a spreadsheet to the right of the table adds them too.

**Success check:** every image you expect is listed once, in the right folder; the ones you want are included; and the open image shows a clear Channel 1 = … order.

Channels are shown in the colors saved in the file by the microscope software (for example green, red and magenta for an AXR ND2). A file with no saved colors is shown in gray. CellQuant never assigns colors of its own: each image uses its own file's colors in its own channel order, even when an analysis finds a channel by name in a file with another channel layout. (The green and magenta fills in step 5 color the objects, not the channels.) Each channel layer is labeled from that image's own file (for example *Channel 1 = Far Red*), so a file with another channel order is labeled correctly.

## Step 2: Find objects

1. Set **Default channel** to the nuclear channel (shown as *Channel N = …* from the file). Without a nuclear stain, use the channel that marks the cells you want to count. If some images need another channel (for example mCherry in some, GFP in others), click **Different channel for some images…**: it opens the **Plan** (also **Analyses ▾ → Plan…** and the **Plan…** button at the top), where you pick the images, a folder or a channel layout, and their channel. The line under the button counts how many images use each channel. Images left on *Default* use the Default channel; one run does them all.
2. Choose a **Method**:
   - **Cellpose (AI model)**: a trained model. Better for crowded or uneven nuclei. The Cellpose engine menu shows which engine is running; the box at the top says whether an NVIDIA GPU was found; Cellpose uses it automatically when it can. Only the settings of the chosen method are shown.
   - **Classical (fast, no GPU)**: good for well separated, evenly bright nuclei. **Threshold** is *Automatic (Otsu)* or *Manual threshold* (a pixel brightness; the marker *cutoff* is set later, in step 5).
3. If an included image is a Z-stack (more than one slice), **Z-stack mode** appears; with flat images it is hidden. Choose how to handle the stacks:
   - **2D: one slice**: only that plane; misses nuclei outside it.
   - **2D: max projection**: the brightest value through all slices. Fast, but nuclei at different depths can merge into one.
   - **2D + stitching (link slices)**: finds nuclei in every slice, then joins outlines that overlap in neighboring slices into one 3D nucleus. Nuclei stacked in depth are counted separately.
   - **True 3D (whole volume)**: segments the stack at once. Slow; it helps only when slices are close together (Z step no more than about twice the pixel size) and there are many of them.

   Each option shows an estimated time per image on this computer. The blue box recommends one based on the computer's GPU and memory and on your images; click **Use recommended** to choose it. Every option stays available. After the first run, the times are measured instead of estimated. The bottom bar shows what is analyzed, for example *3D, 7 slices linked slice by slice*.

   For stitching / true 3D, **Link overlap** sets how much an outline must overlap the next slice's to be the same nucleus (0.25 is Cellpose's usual value; lower if nuclei split across slices, higher if stacked nuclei join). **Brightness: Whole stack** scales every slice the same way, so a dim top or bottom slice still links correctly. **Minimum slices** removes objects found in fewer slices (1 keeps all).
4. When pixel size is known, **Min size** defaults to **5 µm²** to drop debris. **Nucleus diameter (µm)** (default **6**; most nuclei are about 5–7 µm) appears only where it is used: with classic Cellpose, in true 3D, and with Cellpose-SAM once you tick **Resize to nucleus size** (Advanced), which scales images so nuclei match its training size instead of showing each image at its own size (slower for small nuclei). A 6 µm nucleus is about 28 µm².
   *Advanced, Cellpose-SAM only:* **Extra input channels** lets Cellpose-SAM read one or two more channels together with the source channel. A second stain of the same cells (nuclear or membrane) can sharpen outlines and help split touching cells. Be careful with a marker you measure: it can tilt detection toward marker-positive cells and change % positive. Each image uses its channels of the same name (one it lacks is skipped, with a warning), and the mask files and run folder names list them (`<channel>+<extra>`). None ticked: only the source channel is used.
   **Region of interest (optional)** is closed until you need it: open it and tick **Crop to the region of interest before finding objects** to look for objects only around the positive area. It opens by itself when a saved setting already crops.
5. Click **Preview** to try the settings on the area you are looking at. Nothing is saved.
6. Click **Run this image** (next to **Preview**). **Find objects in all images** runs every included image with the current settings. The bar at the bottom shows each step, for example *Finding objects: slice 4 of 7*; **Log** shows every message. Run buttons are greyed out until it finishes. **Cancel** stops after the current step; nothing from the unfinished image is saved. (Cellpose's whole-volume 3D step cannot be stopped part-way; Cancel takes effect when it ends.)
   To try other settings, change them and click **Run this image** again. There is no need to restart CellQuant or go back.
   Objects found elsewhere (a cluster, Cellpose, another CellQuant experiment): click **Load masks…** in step 1 instead and pick their folder of masks (with no experiment open, it asks where to save a new one). The original images are added (you are asked where they are if they moved), each mask, a TIFF of object numbers named after its image (for example *image001_masks.tif*), becomes that image's objects, and step 2's Z-stack mode is set to fit the masks. Nothing is segmented; markers are measured when an image is opened.
7. Zoom in and check several areas. Hold the right mouse button and drag to move the image, whatever tool is on. In 3D, drag the slice slider under the image to check every slice.

**Success check:** outlines sit on the nuclei. Few are missed, merged (two nuclei in one outline), or split (one nucleus in two outlines).

If it is not right:
- Merged nuclei: tick **Watershed** (classical), or use cellpose.
- Debris counted as nuclei: raise **Min size**, or lower the typical diameter if Cellpose is finding too much.
- Faint nuclei missed: lower **Cell probability threshold** (cellpose), or use a manual threshold (classical, Threshold: Manual threshold).

## Step 3: Fix outlines

Fix the outlines before markers are measured. Skip this step if step 2 looked right.

1. To remove something that is not a real object: click **Delete objects**, then click the object in the image; it is deleted at once. **Back** or **Esc** stops. To pick several, click **Select objects**, click an object (**Shift**+click adds more; a deleted object can be picked where it was), then **Delete selected** or **Restore selected**. **Undo** (**Ctrl+Z**) brings back the last one; **Undo all** reverses every edit on the image.
2. To remove many objects at once: click **Draw area**, outline them (click the corners, double-click to finish), then click **Delete in area**. Every object lying entirely inside is deleted (objects crossing the edge stay); **Undo** brings them all back.
3. To redraw outlines: select the *Objects* layer and paint or erase with napari's tools. While some drawing is waiting, **Unrecorded drawing on this image** shows beside the record buttons. It is recorded by itself when you move to another image, leave step 3 for another tab, start a run or an export; **Record drawn edits** records it at once, and **Record all images** saves every image's drawing at once. If recording does not work, the drawing is kept and the reason is shown under the buttons. Closing CellQuant (or opening another experiment) with drawing not recorded asks **Record**, **Discard** or **Cancel**.

The objects found in step 2 are kept; edits are saved as a list applied on top. Running step 2 again with new settings gives new objects, and these edits no longer apply to them.

**Success check:** each object is one nucleus: no debris, merges, or splits left.

## Step 4: Markers

1. Tick the channels you want to count. The channel used to find objects is not listed.
2. Under **Positive when**, choose how an object is called positive:
   - **mean brightness > cutoff** (the usual choice): one number per object, compared with a cutoff.
   - **enough pixels bright**: each pixel of the object is compared with a *pixel level*, and the object is positive when at least the **Min % of object** (for example 30%) is at or above that level. Useful when staining is patchy or covers only part of a nucleus. This is the "positive fraction" rule of CellQuant v1.
3. The first time, click **Set up markers**.

CellQuant measures each marker inside every object and calls each object positive or negative. It picks a starting cutoff (or, for the percent rule, a starting pixel level) automatically, says *Markers measured. Next: check the cutoffs in step 5.* and leaves you here; click **Next** when you are ready.

Once markers exist, the button is gone: ticking or unticking a channel, or changing **Positive when** or **Min % of object**, applies by itself a moment after the last change. A newly ticked channel gets its marker measured; an unticked one has its marker (and the result rows that use it) removed. Markers that stay keep their cutoffs, the cutoffs of single images, objects called by hand and approvals, and result rows you added that do not use a removed marker are kept. CellQuant asks first only when something you made would be lost, and says exactly what: objects called by hand, result rows or approvals tied to a marker that is removed, or cutoffs that start again because you changed the rule.

**By overlap with another analysis.** When the experiment has more than one analysis (see *Several analyses of the same images* below), a second way to call a marker appears under the channel boxes. Use it for cells that are found as objects in two channels, for example nuclei found in one channel and cells found in another: there is no brightness cutoff to pick. Make one analysis per channel and run them, then tick the other analysis under **By overlap with another analysis**. The analysis you are in gets a marker, named like *OTX2 objects*, that is positive when at least the **Minimum overlap** (50 % to start with) of an object lies inside an object the other analysis found in the same image. For each object CellQuant writes the percent of it that is inside (`<channel>_objects_overlap`, 0 to 100) and the call (`<channel>_objects_pos`). Changing **Minimum overlap** changes it for these markers; step 5 can change it for one image. **Also add the reverse marker to that analysis** gives the other analysis the mirror marker (its objects inside this analysis's objects), so you can read the percentage with either channel's objects as the whole; you stay in the analysis you are in. Ticking and unticking apply by themselves, like the channel boxes, and ticking channels or changing **Positive when** never touches these markers.
   - The other analysis's objects are used as they are saved, with the edits you made there. When you change them (delete an object, run that analysis again), this marker is measured again by itself, and the approval of an image it was measured on is cleared because its counts may change.
   - If the other analysis has no objects for an image yet, or found them with another Z-stack handling (flat against 3D), the marker is left blank for that image and the result carries a warning: run that analysis on the image first. A blank object is left out of every count.
   - The percentage is of the objects of the analysis you are in (its objects are the whole). A flat max projection of a Z-stack puts cells from different depths on top of each other, so two cells at different depths can look like overlap; true 3D or 2D with stitching compares volumes and is safer for thick tissue.

**Classes set by hand (optional).** For a group you pick by eye, such as a layer of the tissue, there may be no channel and no cutoff that tells it apart. Under the quick setup, click **Add class…** and type a name (for example *Inner layer*). A class is a marker with nothing to measure: every object starts outside it, and an object is in it only when you put it there in step 5 with **Override calls…**. With two or more classes, choose **One class per object** (the default: putting an object in a class takes it out of the other classes) or **Classes can overlap**. **Remove** takes a class away, with the objects put in it (it asks first). Classes are kept when you tick or untick channels, and a marker with a cutoff is never changed by a class: an object that is positive for a marker and in a class counts as both.

**Success check:** every marker you want is listed, and step 5 shows objects colored green (positive) and magenta (negative).

*Advanced:* **Advanced** lets you measure other statistics (median, total, percent of pixels at or above a level), choose whether a value equal to the cutoff is positive (**at least**) or negative (**above**), measure a ring around each object, subtract background, or set cutoffs by hand. **Remove marker** removes the marker selected in the Markers table, and the result rows that use it.

## Step 5: Check

1. Choose a marker under **Display objects by**. Objects glow green when positive and magenta when negative (a pair that stays distinct with red-green color blindness). Under **Advanced**, **Positive color** and **Negative color** change the colors (remembered on this computer); **Default colors** puts green and magenta back.
2. Drag the **Cutoff** slider, or type a number beside it. The slider runs from the dimmest to the brightest object for this marker; the objects recolor and the counts below change as you drag. **Applies to** (beside the slider) says where a cutoff change goes. **This image** (the default) gives the image shown its own cutoff, marked * in the Images table. **All images** gives the other images this image's cutoff straight away (if some images are already approved, it asks whether to change them too or only the unapproved ones; **Cancel** leaves it on **This image**), and while it stays on **All images**, every later change (the slider, a typed value, **Auto**, **Reset cutoff**, the minimum percent) goes to the same images without asking again. Choose **This image** to stop. It goes back to **This image** when you open another experiment or analysis, or show another marker.
   When a cutoff change clears the approval of images whose percent positive changed, a banner at the top of step 5 says so, with **Undo**, which puts back both the cutoffs and the approvals as they were before the change. The banner goes away when you approve an image, undo, or click ✕.
   With the percent rule, the slider is the minimum percent of each object's pixels that must pass (0-100%). To change the pixel level, type it under **Percent-of-object rule** and click **Apply pixel level**: this image is measured again (objects and your edits are kept). Tick **at most** to ignore pixels brighter than a second level, such as saturated spots. The line above the counts says the rule in words, for example *at least 30% of pixels ≥ 1200*.
   For a marker called by overlap the slider is the minimum percent of the object (0-100%) that lies inside the other analysis's objects, and there is no automatic cutoff. The other analysis's objects are drawn on the same image as outlines in a color of their own (a second layer named like *OTX2 objects (other analysis)*, which cannot be edited), so you can see what each object is compared with; untick **Show OTX2 objects** under **Display objects by** to hide them. They follow the image, the slice and the view, and go when you choose another marker or another step, or when the other analysis has no objects for the image. The line above the counts says the rule in words, for example *at least 50% of the object inside the other analysis's objects*.
   With two or more markers, choose **All markers** under **Display objects by** to set every marker's cutoff for this image at once and see which cells are positive for several markers. Each marker has its own histogram and slider. Each object is colored by its *mix*, the exact set of markers it is positive for: a marker's own color when it is positive for that marker only, a color of its own for each overlap (for example A + B, or A + B + C), and grey when it is negative for all. **Mixes of markers** lists every mix with its count and percent of the counted objects that have a call for every marker; untick **Show** to hide a mix in the image, click its color to change it (remembered on this computer), and **Default colors** puts the starting colors back. **Apply to all images** under it gives every image this image's cutoff for every marker (this view has no **Applies to** choice). **Pop out** moves these controls to a window of their own; close the window (or **Put back**) to return them to step 5. Type in the **Name** column to name a mix, for example *GREEN* for the objects positive for one marker only, or a name for the objects negative for all; the name is the same in every image, replaces the +/- wording in step 6's **This image** table and adds columns to the exports (see step 6). Classes set by hand have no histogram: they are listed under **Classes set by hand** with the number of objects in each. Step 6 also lists how many objects are positive for each set of two or more markers that no report already counts (with three markers, for example, all three together); the counts are saved in `classifications/<image>_combinations.csv`.
3. Optional: to count only part of the tissue, open **Count area (optional)** (a section under the Images table, closed until you open it or an area is set), click **Draw**, outline it in the image (double-click to finish), then **Use for this image** or **Use for all images**. Only objects whose center is inside are counted; **Clear** counts the whole image again.
4. Optional: to correct single objects, or to fill classes set by hand, click **Override calls…** (at the bottom, beside **Approve**). Select objects in the image (click; Shift+click adds or removes one; **Select in area** to draw around several; **Select all** for every counted object; **Select by call…**), then, under **Set selected objects to**, click a button. Each marker with a cutoff has **Positive**, **Negative** and **Use cutoff**: those objects keep that call for that marker whatever the cutoff, and every other object still follows the cutoff. Each class set by hand has a button with its name, and **No class** takes the objects out of every class; the number keys do the same while the window is in front (**1** for the first class, **2** for the second, **0** for no class). The buttons work in every view, **All markers** included, so you can draw around a group of objects and put it in a class in one move. Objects called by hand get a small yellow diamond, are listed in the window (click a row to go to the object) and are marked in the results (`<marker>_pos_by_hand`, `n_called_by_hand`). **Undo** takes back the last call; **Clear hand calls…** takes back every call in this image. An approval is cleared only if the counts change.
5. When the image looks right, click **Approve** (key **A**); the next image that is not yet approved opens. The status line with **Approve** stays at the bottom of the step, so it is always in view. Use the eye icons in napari's layer list to show or hide boundaries, fills and IDs. After a run, open **Review queue**: **Needs a look** or **Failed** makes Previous / Next go through only those (the bottom bar says so); **All included** goes back.

**Success check:** the green objects are the ones you would call positive by eye.

Tips:
- Compare with a negative control image if you have one: its objects should be magenta (negative).
- An object that could not be measured is left out of every count, and the counts say how many.

## Step 6: Results

1. Click **Run all images** (included images, with the analysis shown), or select rows in step 1 and click **Run selected images**. The bar at the bottom shows the image and step, for example *Image 3 of 9: Finding objects: slice 2 of 7*. **Pause** waits after the current step and **Resume** carries on; **Cancel** stops after it, keeping the images already finished. One image failing does not stop the others; the red box at the top lists each failed image and why. To re-run with new settings, change them and click **Run all images** again. With several analyses (see below), **Run all analyses** runs each of them.

   Each image is saved as soon as it finishes. Closing CellQuant during a run asks first (**Exit** or **Stay**). If a run stops part-way (Cancel, CellQuant closed, a crash or a restart of the computer), CellQuant asks the next time it starts or the experiment is opened: **Continue the run** runs only the images left, **Continue with the analysis** keeps what finished and runs nothing, and **Start over** runs every image of that run again (tick **Find objects again in finished images** to segment those again too; otherwise their saved objects are reused). The run log says when and how the run stopped.
2. Under **Export**, choose **Group by** and **Unit** if you want grouped tables; the list **Files that will be written** follows your choices. Click **Export results…** and choose a folder: CellQuant makes a new folder inside it, named like `2026-03-09_1405_Analysis_1` (date, time and the analysis name), and saves the results there, so an earlier export is never overwritten (a second export in the same minute adds `_2`). **Open export folder** opens that new folder. **Open in QuantAnalysis…** opens the statistics window.

The **Results** box shows the numbers for the image on screen, for example *Marker A+ among all objects: 10 of 40 (25.0%)*.

**Success check:** the new export folder contains:

| File | What it holds |
|---|---|
| `objects.csv` | One row per object: its position, size, each marker's brightness, and positive/negative calls. In 3D it also has `centroid_z` and `volume` (µm³), the slices each object spans (`z_slices`, `z_first`, `z_last`), and `z_flag` (*one_slice* or *possibly_merged*, for checking). `area` is the largest cross-section. |
| `image_summary.csv` | One row per image: object count and each percentage. Columns are named after your markers, for example `OTX2_pos_count`, `OTX2_pos_percent` and `OTX2_pos_and_PAX6_pos_percent`. Each mix of markers you named in step 5 adds its own columns, for example `GREEN_count` and `GREEN_percent`, and `objects.csv` gets a `class_name` column. |
| `settings_index.csv` | Which settings produced each image's results. |
| `recipe.yaml` | The settings. **Load settings…** (step 6, *Advanced*) uses it to analyze new images the same way. |

If `mixed_settings.txt` is also there, some images were analyzed with different settings (for example you changed a cutoff after running them). Run all images again before you report numbers.

*Advanced:* **Advanced** lets you add result rows (choose what to **Count** and **among** which objects, for example *Marker B+ among Marker A+*), and **Load settings…**. Settings are saved automatically as you change them.

## Several analyses of the same images

The **Analysis** list at the top of the CellQuant panel, with its **Analyses ▾** menu, lets one experiment hold several analyses of the same images, for example finding objects in each channel in turn, or trying two segmentation methods. Each analysis has its own settings, its own results, its own deleted objects and approvals.

- **Analyses ▾ → One per channel…**: tick the channels; each gets an analysis that finds objects in that channel with the current settings otherwise (method, Z-stack mode, markers).
- **Analyses ▾ → New analysis…**: a copy of the current settings under a new name. Change what you need in steps 2-5, for example the channel in step 2.
- Choose an analysis in the list to see, change, check or run it. Steps 2-5 always show the analysis chosen.
- **Run all analyses** (step 6) runs every included image with each analysis, one after another. Pause and Cancel work as for one analysis; Cancel keeps what is finished and skips the analyses not started.
- **Export all analyses…** (step 6) saves each analysis in its own folder, plus `all_analyses_image_summary.csv`: every analysis's per-image numbers in one table, with `analysis` and `segmentation_channel` columns. They go into a new folder inside the one you choose, named like `2026-03-09_1405_all_analyses`.
- A marker of one analysis can be called by overlap with another analysis's objects (step 4, **By overlap with another analysis**), for cells found as objects in two channels.
- **Analyses ▾ → Rename…** and **Remove** change the list. Removing only takes an analysis off the list; its settings and results stay in the experiment folder.

**Success check:** after **Run all analyses**, choosing each analysis in the list shows outlines found in its channel.

### The Plan: which images each analysis runs, and in which channel

Choose **Analyses ▾ → Plan…** (next to the Analysis list) to open the Plan in a window of its own (double-click its header, or click **⟲**, to dock it beside the image). It lists every image, grouped by **Channel layout** (images whose files list the same channels in the same order), by **Folder**, or by **Channel layout, then folder**. Choose a view:

- **Grid: images × analyses**: one column per analysis. A tick means that analysis runs that image; the cell shows its status (green when analyzed, amber when it needs a look, red when it failed) and the channel objects are found in. Ticking a group's box ticks every image in it.
- **Tree: image ▸ analyses**: under each image, one row per analysis, each with a tick and a **Find objects in** menu.

The bar at the bottom applies a choice to the **selected images** or **all images**, in **all analyses** or one: **Tick**, **Untick**, or **Set channel** (find objects in that channel for those images only; ★ marks such a choice). Right-click a cell for the same choice for one image. Double-click a cell to open that image with that analysis in step 5. **Run all analyses** in step 6 runs each analysis on its ticked images.

Images with another channel layout are analyzed with the channels of the same names: if an analysis finds objects in *Far Red*, a file that stores Far Red first is segmented in its first channel, and each marker is read from the channel with its name. ⚠ marks an image that has no channel of that name, so the position is used; check it, or set its channel.

---

## Coming back later

Open CellQuant, click **Open experiment…**, and choose the results folder. Your images, settings, deletions and results are kept. The Start tab shows where you left off.

## When something looks wrong

| Symptom | First check |
|---|---|
| Installer says conda was not found | Miniforge could not be installed automatically (no internet, or blocked by your organisation). Install Miniforge from https://conda-forge.org/download/, then run `Install CellQuant.bat` again. |
| Install failed | Read the end of `install_last.log`. If the CellQuant folder is in OneDrive or `C:\Program Files`, copy it to `C:\CellQuant-main` and install from there. Check the internet connection and run the installer again, pressing Enter for the default folder. |
| Open CellQuant says it is not installed | Run `Install CellQuant.bat` on this computer. Each computer needs its own install. |
| An image will not open | Use ND2 or TIFF files. Make sure OneDrive files are downloaded (right-click, **Always keep on this device**). Time series are not supported yet. |
| Channels look gray | The file has no saved channel colors. CellQuant shows gray rather than inventing colors. |
| Fewer images than expected | Read the yellow note: it lists folders with no images. Files in CellQuant's own folders (runs, working, exports) are skipped. |
| "Folder has CellQuant results" when creating an experiment | The results folder was used before. **Create new folder** keeps the old results and saves to a new folder beside it. **Overwrite** deletes CellQuant's files there (`experiment.json`, `recipes/`, `runs/`, `edits/`, `exports/`, …), including edits and approvals; your images and other files are kept. |
| "Save results with the images?" when creating an experiment | The results folder is your image folder or inside it. Click **No** and choose another results folder, unless you want them together. |
| "This image has 3 channels, but the experiment's channel list has 4" | Channels are matched by the names stored in the file. Check that image (⚠ in the **Plan**), or set its channel in the Plan. |
| Units say pixels | Enter the pixel size in step 1. |
| Next is greyed out | Read the text beside it: it says what is missing. |
| A red box says the run stopped | Read the message. **Copy details** puts the problem, the technical details and your software versions on the clipboard, and **Open log folder** opens the folder with `cellquant.log` (`%LOCALAPPDATA%\CellQuant` on Windows, `~/.cellquant` on Mac and Linux). To send everything to whoever is helping you, choose **Help → Report a problem…**: it saves a zip of the logs, with no images or data. |
| Nothing is found, or everything is one blob | Check that **Default channel** (or the image's own channel) is the nuclear stain, and try Preview with different settings. |
| Cellpose is slow | Without an NVIDIA GPU, Cellpose runs on the CPU. Use Classic Cellpose, or the classical method. |
| "These settings were made for Cellpose-SAM" (or classic) | Close CellQuant and open it again with the engine the settings were made with, or choose a model for the engine you have. |
| "The GPU was requested but Cellpose ran on the CPU" | The NVIDIA driver may need updating. Run the installer again after updating it. |
| "Graphics driver error", or the viewer window closes on its own | A single error while drawing (common while Cellpose keeps the same GPU busy) is only reported: a run keeps going and saves each image as it finishes. If errors repeat, or the window closes, CellQuant uses software graphics from the next start and keeps using them on this computer. Drawing is a little slower; Cellpose still uses the GPU. After updating the graphics driver, run the installer again and choose **[U] Update** to switch back. |
| 3D: one nucleus appears as two (split across slices) | Lower **Link overlap**, and keep **Brightness** on *Whole stack*. The results flag these as *one_slice*. |
| 3D: two stacked nuclei counted as one | Raise **Link overlap**. The results flag these as *possibly_merged*. |
| 3D option is very slow | The estimate beside each option shows why. Check the GPU box (step 2, top): a usable NVIDIA GPU is used automatically. Or use Classic Cellpose, or a max projection. |
| Percentages changed after rerunning | The cutoff or settings changed. `settings_index.csv` shows which settings each image used. |

For how CellQuant works inside, see `docs/design/CellQuant_v2_manifest_rev2.md` and `docs/STATUS.md`.
