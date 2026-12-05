# Sign Language to Speech

**AI-Based Real-Time Sign Language Recognition and Speech Generation System**  
BCG586 Mini Project · Semester 5 ·  
Department of Computer Science & Design

## Team members

| Name | University Seat Number (USN) |
| --- | --- |
| Ankith Gowda M C | 1MP24CG003 |
| Sushanth B S | 1MP24CG049 |
| Varun S Sugandhi | 1MP24CG057 |
| Yathin S | 1MP24CG063 |

**Project guide:** Dr Madhu Patil

## About the project

Sign Language to Speech is a Windows desktop app that helps a signer communicate a short message to someone unfamiliar with American Sign Language (ASL). The signer performs one expression or digit in front of a webcam, reviews the English text, and presses **Speak** to play it through the laptop speakers. For example, capturing *Hello* and then *Help me* produces “Hello. I need help.”

The team is training the app to recognize **eight everyday expressions and ten digits**. A fresh installation can collect samples immediately. Recognition requires a classifier trained on labeled sign recordings. Once setup is complete and the classifier is in place, the app runs offline.

| Sign | English output | Sign | English output |
| --- | --- | --- | --- |
| Hello | Hello. | Come here | Come here. |
| Thank you | Thank you. | Yes | Yes. |
| I love you | I love you. | No | No. |
| Help me | I need help. | Again / Repeat | Please repeat that. |

The digits **0–9** are recognized individually. For example, signing **7** displays `7` and speaks “seven.”

### How recognition works

OpenCV captures a short webcam clip. MediaPipe tracks up to two hands, and NumPy converts the finger positions and wrist movements into a sequence. A one-dimensional convolutional neural network built with TensorFlow/Keras predicts the sign. The Tkinter interface displays an accepted prediction, and pyttsx3 reads the message using an installed Windows voice.

## Set up and run on Windows

You need **64-bit Python 3.13** with Tcl/Tk, a webcam, speakers, and an internet connection for the one-time setup. Git is optional if you already have a copy of the project folder.

1. **Get the project.** If you already have the files, open PowerShell in the folder containing `setup.ps1` and go to step 2. To get a copy from GitHub once the project files are published, run:

   ```powershell
   git clone https://github.com/VarunSugandhi/Sign_Language.git
   cd Sign_Language
   ```

2. **Install the dependencies once per laptop.** Setup creates a Python environment, installs the packages, and verifies the hand-tracking model.

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup.ps1
   ```

   If setup cannot find Python, append `-Python "C:\path\to\python.exe"` using the location of your Python 3.13 executable.

3. **Launch the app.** Double-click **run.cmd** in File Explorer or run:

   ```powershell
   .\run.cmd
   ```

If this is your first run and the app asks you to train a classifier, follow [Collect samples and train the model](#collect-samples-and-train-the-model). If a teammate has already trained one, copy `sign_classifier.keras` to the workspace’s `models` folder and reopen the app. The [workspace locations](#workspace-locations) are listed below.

## Use the trained app

1. Select **Start camera** in recognition mode. Position yourself so the camera can see both hands throughout the movement.
2. Press **Capture sign** or the spacebar. Wait for the countdown, then perform one sign during the two-second capture.
3. Review the result. An accepted sign appears in the message. If the hand is missing or the prediction is uncertain, the app asks you to try again.
4. Capture the next sign, use **Undo** to remove the last entry, or **Clear** to start over. Press **Speak** to hear the reviewed message.

If Windows selects the wrong webcam, close the app and try the next camera index with `.\run.cmd app.py --camera 1`.

## Collect samples and train the model

**Record one complete performance per sample.** Select **Collect samples**, enter a participant ID and session, choose a label, and start the camera. Press **Record sample**, perform the sign after the countdown, and wait for the save confirmation. The app saves hand landmarks with the label, participant ID, and session. Use the same ID for a person across sessions.

For a four-person team, the following split keeps the final evaluation independent:

| Example participant IDs | Purpose | What to record |
| --- | --- | --- |
| A and B | Train the classifier | Separate performances of each target sign over multiple sessions |
| C | Select the model and confidence threshold | Each target sign plus `OTHER` examples |
| D | Evaluate the finished classifier | Fresh examples of each target sign and `OTHER` |

Use `OTHER` for unrelated hand movements and empty scenes when testing rejection. An empty scene and the ASL digit zero are separate cases. Agree on the sign forms before recording. [ASL University lessons](https://www.lifeprint.com/asl101/lessons/lessons.htm) · [Directional HELP](https://www.lifeprint.com/asl101/pages-signs/h/help.htm) · [AGAIN](https://www.lifeprint.com/asl101/pages-signs/a/again.htm) · [ASL digits](https://www.lifeprint.com/asl101/pages-signs/n/numbers1-10.htm)

Start with `HELLO` and `HELP_ME` to test the full camera-to-speech workflow. A practical starting target is 10–20 clips per label per training signer. Use the actual participant IDs in the commands below.

```powershell
.\run.cmd -m training.train_model --validation-signer C --test-signer D --labels HELLO HELP_ME
```

After collecting the complete vocabulary, train all 18 labels and evaluate on participant D:

```powershell
.\run.cmd -m training.train_model --validation-signer C --test-signer D
.\run.cmd -m training.evaluate_model
```

Each successful training run replaces the active classifier. Restart the app to load it. Evaluation writes a per-label summary, a confusion matrix, and a CSV of individual attempts. Use these results to report recognition accuracy on the held-out signer.

## Workspace locations

By default, the app stores team data under `%LOCALAPPDATA%\BCG586-ASL\workspace`. Paste this path into the File Explorer address bar to open it after recording.

| Path inside the workspace | Contents |
| --- | --- |
| `data\samples\` | One labeled `.npz` landmark file per recording |
| `models\sign_classifier.keras` | Trained classifier, label order, and confidence threshold |
| `results\` | A separate report folder for each evaluation run |

To combine recordings from several laptops, copy their `.npz` files into one workspace’s `data\samples\` folder. To store data elsewhere, set `ASL_WORK_DIR` to the same workspace for collection, training, and evaluation.

## Project files and checks

| Repository path | Purpose |
| --- | --- |
| `app.py` | Desktop interface, webcam preview, and capture controls |
| `features.py`, `recognition.py`, `speech.py` | Hand features, sign prediction, and offline speech |
| `training/` | Sample collection, model training, and evaluation |
| `models/hand_landmarker.task` | Bundled MediaPipe hand tracker |
| `tests/` | Workflow checks using temporary fixtures |

Run the automated checks from the project folder:

```powershell
.\run.cmd -m unittest discover -s tests
```
