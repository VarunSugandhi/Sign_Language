# Sign Language to Speech

**AI-Based Real-Time Sign Language Recognition and Speech Generation System**

BCG586 Mini Project · Semester 5 · VTU 2022 Scheme · Department of Computer Science & Design

## Team members

| Name | University Seat Number (USN) |
| --- | --- |
| Ankith Gowda M C | 1MP24CG003 |
| Sushanth B S | 1MP24CG049 |
| Varun S Sugandhi | 1MP24CG057 |
| Yathin S | 1MP24CG063 |

Project guide : **Dr. Madhu Patil, Prof and HOD, Dept of CSD, BGSCET**

## About the project

Sign Language to Speech is an offline Windows desktop app. A webcam tracks the signer's hands, one trained classifier recognizes **29 isolated signs**, and an installed Windows voice reads the editable English message. The vocabulary combines selected American Sign Language (ASL) signs, everyday gestures and digits. The app joins individual results into a message. Full ASL sentence translation is outside its scope.

**You can start signing immediately after setup.** Training is optional.

| Signs you can try | Supported signs |
| --- | --- |
| Everyday | Hello, Thank you, Yes, No, Finished, I love you, Again |
| Essentials | Please, Help me, Sorry, Goodbye, Water, Food / Eat, Okay |
| Gestures | Hi, Thumbs Up / Like, Thumbs Down / Dislike, Come here, Stop |
| Numbers | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 |

Select a sign to open its offline demonstration. **Sign guide** also offers search, replay and slow motion. Five signs have video demonstrations, and the other 24 use illustrated hand poses. For **Hi**, wave sideways. For **Hello**, move a flat hand outward from your forehead. For **Goodbye**, bend and reopen the fingers twice. For **Okay**, form O followed by K.

**Again** adds “Please repeat that.” The thumbs gestures show both meanings in the message and speak “Thumbs up” or “Thumbs down.” **Food / Eat** is one sign and speaks “Food.”

**Help me always asks for confirmation.** The source clips are labeled Help. The model detects the gesture but cannot tell who needs help. Select **Add** to include “I need help.” This also applies when Auto speak is enabled. See [ASL University’s explanation of directional Help](https://www.lifeprint.com/asl101/pages-signs/h/help.htm).

## Set up and run on Windows

You need **64-bit Python 3.13** with Tcl/Tk, a webcam, speakers, and an internet connection for the one-time setup. Git is optional if you already have a copy of the project folder.

1. **Get the project.** If you already have the files, open PowerShell in the folder containing `setup.ps1` and go to step 2. To get a copy from GitHub, run the following commands.

   ```powershell
   git clone https://github.com/VarunSugandhi/Sign_Language.git
   cd Sign_Language
   ```

2. **Install the dependencies once per laptop.** Setup creates a Python environment, installs the packages, verifies the model bundle and attempts to build a Windows launcher.

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup.ps1
   ```

   If setup cannot find Python, append `-Python "C:\path\to\python.exe"` using the location of your Python 3.13 executable.

3. **Launch the app.** Double-click **Sign Language.exe** in the project folder. The launcher depends on the project files and the installed Python environment. If the launcher is unavailable or you want to see startup diagnostics, double-click **run.cmd** or run the following command.

   ```powershell
   .\run.cmd
   ```

### Optional portable Windows folder

On a configured development computer, run `powershell -ExecutionPolicy Bypass -File .\build-launcher.ps1` and then `.\run.cmd build_portable.py`. Use an empty output folder. For a fresh shareable archive, use `.\run.cmd build_portable.py --zip` instead. Extract all of `results/Sign Language Windows.zip` and follow **START HERE.txt**. Both builds check the classifier and hand tracker before finishing. The build copies the project environment and the current classifier into `results/portable`. Keep that entire folder together and open **Sign Language.exe** inside it. The portable copy is a snapshot. Continue training in the original project. The camera and installed Windows voices still come from the computer running the app.

## Build and speak a message

1. In **Sign & speak**, select **Continuous** and click **Start camera**. The app loads recognition in the background. Bring your hand into view and check the tracking indicator.
2. Click **Capture sign** once. If the app is still loading, wait for **Capturing** or choose **Cancel start**. Perform a sign, such as **Hi**, and keep your hand visible until it is recognized. There is no countdown in this mode.
3. **Lower your hands out of view briefly between signs.** A held pose counts once. To repeat a sign, lower your hand and show it again.
4. For **Hi**, wave back and forth. When a short sign finishes, the app checks whether it still recognizes the sign with small changes to timing and framing. Uncertain signs need confirmation. For any suggestion, choose **Add**, **Try again** or **Dismiss**. With the default settings, starting the next sign after lowering your hands skips an unconfirmed suggestion. Enable **Review every sign before adding** in **Settings** for explicit confirmation.
5. Click **Stop capturing** to pause recognition and keep the preview open. Click **Stop camera** to release the webcam.
6. Edit the text directly, or use **Undo**, **Copy** and **Clear**. Select **Speak** to hear the message. Use **Stop speech** to interrupt playback or use **Replay** to hear the last spoken text again. Consecutive digits form one number, such as 123. Press **F11** to toggle fullscreen. **Auto speak** reads each newly accepted sign.

**Single sign** mode records one two-second clip per click after a countdown. Wait for **Sign now** in this mode, **Teach signs** and **Team webcam test**. The spacebar activates the capture control when focus is outside text fields. Escape stops continuous capture.

### Camera and speech settings

- Stop the camera before changing **Camera number** in **Settings**. Try `1` for a second webcam. You can also launch with `.\run.cmd app.py --camera 1`.
- Toggle the colored hand points and lines, choose an installed Windows voice, and adjust speed and volume. Preferences carry over between sessions.
- If tracking is lost, bring the whole hand into view and improve the lighting. If the model is unsure, check the movement in **Sign guide** and perform it again. The percentage beside the last sign describes how confident the model was in that prediction.

### How recognition works

OpenCV captures the webcam image. MediaPipe extracts 21 landmarks per hand for up to two hands. The TensorFlow/Keras classifier uses 24 time steps of hand shape and motion. Continuous mode reuses live landmarks, looks for matching predictions across overlapping windows and can check a shorter sign when the hand leaves view. The app rejects low scores and long one-way swipes. The classifier uses a 90% score cutoff, raised to 96% for Help, Stop, 1, Please and I love you. Accepted predictions below 98% need review. Continuous capture also checks stability before adding a sign. Help always needs confirmation. Windows SAPI provides offline speech.

## Team webcam test

Open **Team webcam test** and follow the participant, round and sign prompts. Click **Record attempt** when ready. Four participants each perform both thumbs gestures and all ten digits twice, for **96 attempts**. The app saves each result locally, shows correct counts by sign and resumes unfinished tests for the same model version. This is a timed test of 12 labels. Check continuous use and everyday signs separately.

## Recognition results

These development results use previously collected recordings. The continuous replay simulates a two-second clip and a short pause. It counts the first proposed label, including suggestions that require review. Live performance varies with the signer, lighting and camera.

| Recorded examples | Single sign | Continuous replay |
| --- | ---: | ---: |
| All 29 signs, public clips | 411/502 (81.9%) | 411/502 (81.9%) |
| Original 22 signs | 323/387 | 323/387 |
| Seven Essentials | 88/115 | 88/115 |
| Digits, included in the original set | 104/112 | 105/112 |
| Thumbs Up / Like | 28/41 | 27/41 |
| Thumbs Down / Dislike | 43/47 | 42/47 |
| Unrelated movements correctly rejected | 18/44 | 11/44 |
| Saved team webcam clips | 9/11 | 9/11 |

The table uses the same saved landmarks for each comparison. In a separate check, reprocessing the 39 previously untracked videos and retaining the other 463 feature sequences gave 417/502 correct single-sign predictions (83.1%). This partial rerun does not measure live webcam accuracy.

The classifier was fine-tuned on 321 clips from [DSL-46](https://osf.io/t92sd/) for Again, Help, Finished, No and Hello. The [dataset paper](https://www.mdpi.com/1424-8220/23/1/2) describes how the examples were recorded. The two-handed Come gesture was excluded because the guide teaches one-finger beckoning. Short tracking gaps can trigger a second check. Very fast signs and suggestions recovered by filling a gap need confirmation.

The Essentials update trained the same classifier on 219 usable examples of the seven Essentials alongside older data. Water clips previously counted as unrelated are now scored as Water. The 11 team clips cover only digits 1 and 2 and both thumbs gestures. Continuous mode recovered one fragmented thumbs-up recording for review by checking three visible poses with the same classifier.

| Essentials | Single sign | Continuous replay |
| --- | ---: | ---: |
| Please | 15/21 | 16/21 |
| Help gesture, before confirmation | 8/13 | 6/13 |
| Sorry | 10/12 | 10/12 |
| Goodbye | 14/19 | 14/19 |
| Water | 15/18 | 16/18 |
| Food / Eat | 17/22 | 17/22 |
| Okay | 9/10 | 9/10 |

In continuous replay, 277 of 502 supported clips were added correctly without confirmation and 5 were added incorrectly. The remaining correct predictions needed review. Of 44 unrelated clips, 3 were automatically added. A separate test of 41 one-way swipes produced 2 automatic additions. These are replay results and may differ on a webcam. Enable **Review every sign before adding** if you want to check each prediction before speech.

Training sources include [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/), [WLASL](https://dxli94.github.io/WLASL/), [Sign Language Digits](https://github.com/ardamavi/Sign-Language-Digits-Dataset), [Kaggle ASL digits](https://www.kaggle.com/datasets/rayeed045/american-sign-language-digit-dataset), [Jester](https://www.qualcomm.com/developer/software/jester-dataset), [Sparsh Gupta's gesture dataset](https://github.com/imsparsh/Gesture-Recognition-Dataset) and [PopSign](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/). See [guide credits](assets/sign-guide/CREDITS.txt) for demonstration sources.

## Collect samples and train the model

Training updates the existing `models/public_signs.keras` file. Record examples only when you want to improve or extend the vocabulary. The app saves hand landmarks locally.

### Your first recording

1. Double-click **run.cmd**. Click **Teach signs**, then **Start camera**.
2. Type `A` into **Participant ID** if you are the first person recording. Leave **Session** at today's date. Use the same ID every time you record. If you already use an ID such as `57`, keep using it.
3. Choose **Hi** from the sign menu. Press **Record example**. When the app says **Sign now**, wave your open hand side to side once. The camera captures two seconds.
4. Wait for **Saved Hi** and watch the counter increase. Press **Record example** again for each fresh performance.
5. Repeat for **Thumbs up** and **Thumbs down**. Make a fist, point your thumb up or down, and hold it in view for the capture.

For consistent recordings, everyone should use the sideways wave for `HI` and a flat hand moving outward from the forehead for `HELLO`. The app uses these two greeting forms to choose the English wording. [HI wave](https://www.lifeprint.com/asl101/pages-signs/h/hello.htm) · [HELLO demonstration](https://www.handspeak.com/word/1015/)

### Record examples with your team

Use one laptop and take turns in front of the camera. Change **Participant ID** when the person changes. These counts are suggested starting points. The training window shows your actual counts.

| Participant IDs | Role | Suggested recordings for three-sign training |
| --- | --- | --- |
| A and B | Teach the model | Each person records 10 clips for each of the three gestures (30 per person) |
| C | Check the model during training | 5 clips per gesture, plus 5 labeled `OTHER` (20 total) |
| D | Test the saved model later | 5 new clips per gesture, plus 5 labeled `OTHER` |

Choose **Other movement** to record `OTHER` examples, such as adjusting a sleeve or leaving the frame empty. These examples help the app decide when to ask you to try again. Keep each person's ID consistent across sessions and laptops.

### Train and try the model

1. In **Teach signs**, click **Review recordings & train**. Select **Three signs** for Hi, Thumbs up, and Thumbs down, or choose a single sign or **Full vocabulary**. Set **Validation participant** to C and **Final test participant** to D, or enter the IDs your teammates actually used. The app pools the remaining participants for training. Use a final tester whose recordings have never been used for training or validation.
2. The training window names the next missing example and who should record it. Click **Back to recording**, record the example, and reopen **Review recordings & train** to check progress. Only validation needs **Other movement** at this stage. You can leave the **Final test** column at zero until evaluation.
3. Click **Train model**. The app continues from the weights in `models/public_signs.keras`, saves the update there, and returns to **Sign & speak**.
4. Start the camera if needed. Choose **Single sign**, click **Capture sign**, wait for **Sign now**, and wave. When **Hi.** appears, click **Speak**. Test thumbs up and thumbs down the same way. If signs get mixed up, collect more varied examples from the training participants and train again.

### Improve individual signs and digits

To improve **Help me**, choose it in **Teach signs** and record examples with both training and validation participants. Use **Full vocabulary** when your team has training and validation recordings for all 29 labels. [STOP](https://www.lifeprint.com/asl101/pages-signs/s/stop.htm) · [FINISHED](https://www.lifeprint.com/asl101/pages-signs/f/finish.htm)

The team can use these demonstrations to agree on the remaining sign forms. [ASL University lessons](https://www.lifeprint.com/asl101/lessons/lessons.htm) · [Directional HELP](https://www.lifeprint.com/asl101/pages-signs/h/help.htm) · [AGAIN](https://www.lifeprint.com/asl101/pages-signs/a/again.htm) · [ASL digits](https://www.lifeprint.com/asl101/pages-signs/n/numbers1-10.htm)

### Continue training with a dataset

For more examples of signs the classifier already knows, run `training.update_model` on the training laptop with the prepared replay data in `results/public-training`. The updater starts from the saved weights, mixes the new examples with earlier training data, and validates the update before saving it to `models/public_signs.keras`. It skips a dataset the same model has already fully used.

The following commands prepare the Kaggle ZIP and include all usable photos in training. Separate validation videos guide model selection. The bundled classifier has already completed this pass. [American Sign Language Digit Dataset on Kaggle](https://www.kaggle.com/datasets/rayeed045/american-sign-language-digit-dataset)

```powershell
.\run.cmd -m training.prepare_digit_photos "$env:USERPROFILE\Downloads\american-sign-language-digit-dataset.zip" results/digit-update/photos.npz
.\run.cmd -m training.update_model results/digit-update/photos.npz --source "Kaggle ASL Digits (rayeed045)" --include-reserved --epochs 8
```

For another source, prepare an NPZ with the arrays `features` (`N × 134` for held poses or `N × 24 × 134` for clips), `labels` (one existing label per example), and `schema` (the project's feature schema number). Run `training.update_model` with that file and its source name. By default the updater reserves some examples for validation. The replay cache under `results/public-training` is local to the training laptop. The GitHub repository includes the trained classifier for immediate use after setup.

### Train and evaluate from PowerShell

The following example updates the shared classifier with your three recorded gestures. Replace C and D with the actual participant IDs. Change the labels after `--labels` to select other recorded signs, or omit the flag for all 29 labels.

```powershell
.\run.cmd -m training.train_model --validation-signer C --test-signer D --labels HI THUMBS_UP THUMBS_DOWN
```

After participant D records fresh examples of the selected signs plus `OTHER`, run the evaluation.

```powershell
.\run.cmd -m training.evaluate_model
```

Restart the app after training from PowerShell to load the updated classifier. Evaluation writes a per-label summary, a confusion matrix, and a CSV of individual attempts for the final test participant.

## Workspace locations

By default, the app stores team data under `%LOCALAPPDATA%\BCG586-ASL\workspace`. Paste this path into the File Explorer address bar to open it after recording.

| Path inside the workspace | Contents |
| --- | --- |
| `data\samples\` | One labeled `.npz` landmark file per recording |
| `results\` | Per-model webcam test databases and evaluation reports |
| `settings.json` | Saved camera, recognition and speech preferences |

To combine recordings from several laptops, copy their `.npz` files into one workspace’s `data\samples\` folder. To store data elsewhere, set `ASL_WORK_DIR` to the same workspace for collection, training, and evaluation.

## Project files and checks

| Repository path | Purpose |
| --- | --- |
| `app.py`, `continuous.py`, `camera_preview.py` | Camera controls, live tracking and recognition timing |
| `workspace.py`, `interface.py`, `sign_guide.py`, `preferences.py` | Desktop screens, offline demonstrations and settings |
| `setup.ps1`, `build-launcher.ps1`, `launcher.cs`, `run.cmd` | Setup and Windows launch options |
| `features.py`, `recognition.py`, `speech.py` | Hand features, sign prediction, and offline speech |
| `training/` | Sample collection, model training, and evaluation |
| `models/public_signs.keras` | One sign classifier, bundled hand tracker, label order, and confidence threshold |
| `tests/` | Workflow checks using temporary fixtures |

Run the automated checks from the project folder.

```powershell
.\run.cmd -m unittest discover -s tests
```

To compare single-sign predictions with continuous replay, run the first command on your saved samples. The second command requires the prepared public data on the training laptop.

```powershell
.\run.cmd -m training.evaluate_stream
.\run.cmd -m training.evaluate_stream --public results/public-training
```
