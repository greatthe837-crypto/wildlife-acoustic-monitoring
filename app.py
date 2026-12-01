import os, tempfile, traceback
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024
ALLOWED = {"wav","mp3","flac","ogg","m4a"}

_model = None
_model_error = None

def load_model():
    global _model, _model_error
    if _model is not None:
        return _model
    if _model_error:
        raise RuntimeError(_model_error)
    try:
        import birdnet
        # Load the BirdNET 2.4 acoustic model through the official Python package.
         _model = birdnet.load("acoustic", "3.0", "onnx")
        return _model
    except Exception as exc:
        _model_error = f"AI model could not initialize: {exc}"
        raise RuntimeError(_model_error)

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/health")
def health():
    return jsonify(status="ok", ai="BirdNET lazy-load", ready=(_model is not None))

@app.post("/api/identify")
def identify():
    if "audio" not in request.files:
        return jsonify(error="Please choose an audio recording first."), 400
    f = request.files["audio"]
    if not f.filename:
        return jsonify(error="The selected file has no name."), 400
    ext = f.filename.rsplit(".",1)[-1].lower() if "." in f.filename else ""
    if ext not in ALLOWED:
        return jsonify(error="Unsupported audio format. Use WAV, MP3, FLAC, OGG, or M4A."), 400
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix="."+ext) as tmp:
            tmp_path = tmp.name
            f.save(tmp_path)
        model = load_model()
        predictions = model.predict(tmp_path)
        # BirdNET package returns a prediction object; normalize DataFrame/list-like safely.
        rows = []
        if hasattr(predictions, "to_dict"):
            try:
                rows = predictions.to_dict(orient="records")
            except TypeError:
                rows = predictions.to_dict()
        elif isinstance(predictions, list):
            rows = predictions
        else:
            rows = list(predictions) if predictions is not None else []
        parsed = []
        for row in rows:
            if isinstance(row, dict):
                species = row.get("species_name") or row.get("species") or row.get("label") or row.get("common_name") or str(row)
                score = row.get("confidence") or row.get("score") or row.get("probability")
                scientific = row.get("scientific_name")
                start = row.get("start_time")
            elif isinstance(row, (tuple,list)) and len(row)>=2:
                species, score = row[0], row[1]
                scientific = None; start = None
            else:
                continue
            try: score = float(score)
            except (TypeError,ValueError): score = None
            if isinstance(species,str) and "_" in species and not scientific:
                scientific, species = species.split("_",1)
            parsed.append({"name": str(species), "scientific_name": scientific, "score": score, "start_time": start})
        parsed.sort(key=lambda x: (x["score"] is not None, x["score"] or 0), reverse=True)
        if not parsed:
            return jsonify(error="The model completed but did not find a recognizable animal sound. Try a clearer recording or a shorter clip."), 200
        return jsonify(status="success", detections=parsed[:10], note="Model scores are similarity/confidence outputs, not guarantees of correctness.")
    except Exception as exc:
        app.logger.exception("Identification failed")
        return jsonify(error="Identification failed. The AI service may still be starting, or the recording may be unsupported. Please try again shortly.", detail=str(exc)), 503
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try: os.remove(tmp_path)
            except OSError: pass

@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File is too large. Please upload an audio file under 30 MB."), 413

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
