"""Evaluate the saved bundle once on the reserved test signer."""
import csv
from datetime import datetime
from uuid import uuid4

from project import OTHER, RESULTS
from recognition import Recognizer
from training.dataset import load_samples
from training.train_model import require_labels


def evaluate(recognizer, samples, folder=RESULTS):
    labels = recognizer.config.get("evaluation_labels", recognizer.labels)
    signer = recognizer.config.get("test_signer")
    if not signer:
        raise ValueError("Choose a final test participant in Teach signs when training on your recordings.")
    if signer in [*recognizer.config["train_signers"], recognizer.config["validation_signer"]]:
        raise ValueError("Test signer overlaps development data.")
    rows = [s for s in samples if s.signer == signer and s.label in (*labels, OTHER)]
    require_labels(rows, [*labels, OTHER], f"Test signer {signer}")
    predictions = []
    for sample in rows:
        guess, score = recognizer.predict(sample.features)
        predictions.append((sample.session, sample.label, guess or "RETRY", score))
    run = folder / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6])
    run.mkdir(parents=True)
    with (run / "attempts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["session", "actual", "prediction", "confidence"])
        writer.writerows(predictions)
    with (run / "confusion.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        columns = [*recognizer.labels, "RETRY"]
        writer.writerow(["actual / predicted", *columns])
        for label in [*labels, OTHER]:
            guesses = [g for _, actual, g, _ in predictions if actual == label]
            writer.writerow([label, *(guesses.count(c) for c in columns)])
    known = [(a, g) for _, a, g, _ in predictions if a != OTHER]
    background = [g for _, a, g, _ in predictions if a == OTHER]
    lines = [f"Held-out signer: {signer}", f"Confidence threshold: {recognizer.threshold:.2f}",
             f"Correct supported signs: {sum(a == g for a, g in known)}/{len(known)}",
             f"Supported signs rejected: {sum(g == 'RETRY' for _, g in known)}/{len(known)}",
             f"Unrelated clips falsely accepted: {sum(g != 'RETRY' for g in background)}/{len(background)}"]
    for label in labels:
        guesses = [g for a, g in known if a == label]
        lines.append(f"{label}: {guesses.count(label)}/{len(guesses)} correct")
    (run / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), f"\nReports: {run}")
    return run


if __name__ == "__main__":
    try:
        evaluate(Recognizer(), load_samples())
    except (ValueError, OSError) as error:
        raise SystemExit(str(error))
